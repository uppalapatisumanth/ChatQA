"""
Quota Ledger — Tracks and enforces daily Gemini API quotas per model in Pacific Time (America/Los_Angeles).

Persists request counts in a local JSON ledger file (`gemini_quota_ledger.json`).
Enforces pre-run checks to refuse starting any run (including health gate) if remaining
requests are fewer than the required budget.
"""
import os
import json
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

# Pacific Time Zone
try:
    from zoneinfo import ZoneInfo
    PACIFIC_TZ = ZoneInfo("America/Los_Angeles")
except Exception:
    # Fallback for systems without tzdata: PDT is UTC-7, PST is UTC-8
    PACIFIC_TZ = timezone(timedelta(hours=-7))

DEFAULT_LEDGER_FILENAME = "gemini_quota_ledger.json"
DEFAULT_DAILY_LIMIT = 20  # Free tier default limit per model per day


def get_pacific_now() -> datetime:
    """Returns current datetime in Pacific Time."""
    return datetime.now(PACIFIC_TZ)


def get_pacific_date_str() -> str:
    """Returns current date formatted as YYYY-MM-DD in Pacific Time."""
    return get_pacific_now().strftime("%Y-%m-%d")


class QuotaLedger:
    """
    Thread-safe / process-aware local quota ledger for Gemini requests.
    """

    def __init__(
        self,
        ledger_path: Optional[Path] = None,
        default_daily_limit: int = DEFAULT_DAILY_LIMIT,
        daily_limit: Optional[int] = None,
    ):
        if daily_limit is not None:
            default_daily_limit = daily_limit
        if ledger_path is not None:
            self.ledger_path = Path(ledger_path)
        else:
            # Default to repo root
            root = Path(__file__).resolve().parent.parent.parent.parent
            self.ledger_path = root / DEFAULT_LEDGER_FILENAME
        self.default_daily_limit = default_daily_limit

    def _normalize_model_name(self, model: str) -> str:
        """Strips prefixes like models/ to maintain consistent keys."""
        return model.split("/")[-1].strip().lower()

    def load_data(self) -> Dict[str, Any]:
        """Loads ledger data from disk, initializing if missing or invalid."""
        if not self.ledger_path.exists():
            return {"date": get_pacific_date_str(), "models": {}, "history": []}
        try:
            with open(self.ledger_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return {"date": get_pacific_date_str(), "models": {}, "history": []}
            return data
        except Exception as e:
            logger.warning(f"Error loading quota ledger from {self.ledger_path}: {e}")
            return {"date": get_pacific_date_str(), "models": {}, "history": []}

    def save_data(self, data: Dict[str, Any]) -> None:
        """Atomically saves ledger data to disk."""
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = self.ledger_path.with_suffix(".tmp")
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            temp_path.replace(self.ledger_path)
        except Exception as e:
            logger.error(f"Failed to save quota ledger to {self.ledger_path}: {e}")

    def _ensure_current_day(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """If stored date differs from today's Pacific date, archives to history and resets models."""
        today = get_pacific_date_str()
        stored_date = data.get("date")
        if stored_date != today:
            if stored_date and data.get("models"):
                history = data.get("history", [])
                history.append({
                    "date": stored_date,
                    "models": data.get("models", {}),
                })
                # Keep last 30 days of history
                data["history"] = history[-30:]
            data["date"] = today
            data["models"] = {}
        return data

    def get_current_pacific_day(self) -> str:
        """Returns current date formatted as YYYY-MM-DD in Pacific Time."""
        return get_pacific_date_str()

    def set_model_config(
        self,
        model: str,
        daily_limit: Optional[int] = None,
        rpm: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Configures per-model daily limit and requests-per-minute (RPM)."""
        norm_model = self._normalize_model_name(model)
        data = self.load_data()
        data = self._ensure_current_day(data)
        if "model_configs" not in data:
            data["model_configs"] = {}
        cfg = data["model_configs"].get(norm_model, {})
        if daily_limit is not None:
            cfg["daily_limit"] = int(daily_limit)
        if rpm is not None:
            cfg["rpm"] = int(rpm)
        data["model_configs"][norm_model] = cfg

        if norm_model in data.get("models", {}):
            if daily_limit is not None:
                data["models"][norm_model]["daily_limit"] = int(daily_limit)
                data["models"][norm_model]["limit"] = int(daily_limit)
            if rpm is not None:
                data["models"][norm_model]["rpm"] = int(rpm)

        self.save_data(data)
        logger.info(f"[QUOTA LEDGER] Updated config for {norm_model}: {cfg}")
        return cfg

    def get_model_config(self, model: str) -> Dict[str, Any]:
        """Returns configuration dictionary for model."""
        norm_model = self._normalize_model_name(model)
        data = self.load_data()
        return data.get("model_configs", {}).get(norm_model, {})

    def get_daily_limit(self, model: str) -> int:
        """Returns effective daily limit for model."""
        norm_model = self._normalize_model_name(model)
        data = self.load_data()
        cfg_limit = data.get("model_configs", {}).get(norm_model, {}).get("daily_limit")
        if cfg_limit is not None:
            return int(cfg_limit)
        model_limit = data.get("models", {}).get(norm_model, {}).get("daily_limit")
        if model_limit is not None:
            return int(model_limit)
        return self.default_daily_limit

    def get_rpm(self, model: str) -> int:
        """Returns configured requests-per-minute for model (default: 5)."""
        norm_model = self._normalize_model_name(model)
        data = self.load_data()
        cfg_rpm = data.get("model_configs", {}).get(norm_model, {}).get("rpm")
        if cfg_rpm is not None:
            return int(cfg_rpm)
        return int(os.environ.get("GEMINI_RPM", "5"))

    def get_pacing_seconds(self, model: str) -> float:
        """Calculates minimum spacing between calls in seconds based on RPM."""
        rpm = self.get_rpm(model)
        if rpm <= 0:
            return 0.0
        # If explicitly set via env var, honor it
        if "GEMINI_PACING_SECONDS" in os.environ:
            return float(os.environ["GEMINI_PACING_SECONDS"])
        return max(0.5, 60.0 / rpm)

    def get_used_requests(self, model: str) -> int:
        """Returns number of requests recorded today in Pacific time for model."""
        norm_model = self._normalize_model_name(model)
        data = self.load_data()
        data = self._ensure_current_day(data)
        model_info = data.get("models", {}).get(norm_model, {})
        return int(model_info.get("used", model_info.get("requests_used", 0)))

    def set_used_requests(self, model: str, count: int) -> int:
        """
        Sets today's used count for model (e.g. copied from Google AI Studio).
        Returns the updated count.
        """
        norm_model = self._normalize_model_name(model)
        data = self.load_data()
        data = self._ensure_current_day(data)
        today = data["date"]
        limit = self.get_daily_limit(model)
        rpm = self.get_rpm(model)

        if norm_model not in data["models"]:
            data["models"][norm_model] = {
                "limit": limit,
                "daily_limit": limit,
                "rpm": rpm,
            }

        data["models"][norm_model]["used"] = int(count)
        data["models"][norm_model]["requests_used"] = int(count)
        data["models"][norm_model]["last_update_pacific"] = get_pacific_now().isoformat()
        self.save_data(data)
        logger.info(
            f"[QUOTA LEDGER] Set used count for {norm_model} to {count} "
            f"(Pacific date: {today}, limit: {limit})"
        )
        return int(count)

    def get_remaining_requests(self, model: str, daily_limit: Optional[int] = None) -> int:
        """Returns remaining allowed requests today in Pacific time."""
        limit = daily_limit if daily_limit is not None else self.get_daily_limit(model)
        used = self.get_used_requests(model)
        return max(0, limit - used)

    def record_request(self, model: str, count: int = 1) -> int:
        """
        Records 1 or more requests against the specified model for the current Pacific day.
        Returns the new total requests used today for that model.
        """
        norm_model = self._normalize_model_name(model)
        data = self.load_data()
        data = self._ensure_current_day(data)
        today = data["date"]
        limit = self.get_daily_limit(model)
        rpm = self.get_rpm(model)

        if norm_model not in data["models"]:
            data["models"][norm_model] = {
                "used": 0,
                "requests_used": 0,
                "limit": limit,
                "daily_limit": limit,
                "rpm": rpm,
                "last_request_pacific": get_pacific_now().isoformat(),
            }

        prev = int(data["models"][norm_model].get("used", data["models"][norm_model].get("requests_used", 0)))
        new_total = prev + count
        data["models"][norm_model]["used"] = new_total
        data["models"][norm_model]["requests_used"] = new_total
        data["models"][norm_model]["last_request_pacific"] = get_pacific_now().isoformat()

        self.save_data(data)
        logger.info(
            f"[QUOTA LEDGER] Recorded {count} request(s) for {norm_model}. "
            f"Total today ({today} Pacific): {new_total}/{limit}"
        )
        return new_total

    def check_quota(self, model: str, needed: int = 1, daily_limit: Optional[int] = None) -> Tuple[bool, int, int]:
        """
        Checks if there are at least `needed` requests remaining today.
        Returns (has_enough: bool, remaining: int, needed: int).
        """
        remaining = self.get_remaining_requests(model, daily_limit=daily_limit)
        return (remaining >= needed, remaining, needed)

    def assert_quota_available(self, model: str, needed: int = 1, daily_limit: Optional[int] = None) -> None:
        """
        Asserts that sufficient quota remains for model.
        Raises RuntimeError with helpful message if insufficient.
        """
        has_enough, remaining, needed = self.check_quota(model, needed=needed, daily_limit=daily_limit)
        if not has_enough:
            today = get_pacific_date_str()
            raise RuntimeError(
                f"Gemini daily quota exhausted or insufficient (daily quota exceeded): "
                f"Refusing to start run: needed {needed}, remaining {remaining}. "
                f"Remaining Gemini requests today ({remaining}) for model '{model}' "
                f"is fewer than the run needs ({needed}). Daily limit resets at midnight Pacific Time "
                f"(current date in Pacific: {today})."
            )


# Default global ledger instance
global_quota_ledger = QuotaLedger()


def main():
    """CLI utility for managing local quota ledger counts and configuration."""
    import argparse
    parser = argparse.ArgumentParser(description="Manage Gemini Local Quota Ledger")
    parser.add_argument("--set-used", nargs=2, metavar=("MODEL", "COUNT"), help="Set today's used request count for MODEL to COUNT")
    parser.add_argument("--set-limit", nargs=2, metavar=("MODEL", "LIMIT"), help="Set daily request limit for MODEL")
    parser.add_argument("--set-rpm", nargs=2, metavar=("MODEL", "RPM"), help="Set requests-per-minute rate limit for MODEL")
    parser.add_argument("--show", nargs="?", const="all", metavar="MODEL", help="Show quota status for MODEL or all models")

    args = parser.parse_args()

    ledger = global_quota_ledger

    if args.set_used:
        model, count_str = args.set_used
        count = int(count_str)
        updated = ledger.set_used_requests(model, count)
        rem = ledger.get_remaining_requests(model)
        limit = ledger.get_daily_limit(model)
        print(f"[QUOTA LEDGER] Set '{model}' used requests to {updated}. Remaining: {rem}/{limit} (Pacific Date: {ledger.get_current_pacific_day()})")

    if args.set_limit:
        model, limit_str = args.set_limit
        limit = int(limit_str)
        ledger.set_model_config(model, daily_limit=limit)
        rem = ledger.get_remaining_requests(model)
        print(f"[QUOTA LEDGER] Set '{model}' daily limit to {limit}. Remaining: {rem}/{limit}")

    if args.set_rpm:
        model, rpm_str = args.set_rpm
        rpm = int(rpm_str)
        ledger.set_model_config(model, rpm=rpm)
        pacing = ledger.get_pacing_seconds(model)
        print(f"[QUOTA LEDGER] Set '{model}' RPM to {rpm} (minimum call spacing: {pacing:.1f}s)")

    if args.show or (not args.set_used and not args.set_limit and not args.set_rpm):
        target = args.show if (args.show and args.show != "all") else None
        data = ledger.load_data()
        today = ledger.get_current_pacific_day()
        print(f"\n{'='*60}")
        print(f"  GEMINI QUOTA LEDGER STATUS (Pacific Date: {today})")
        print(f"{'='*60}")
        if target:
            used = ledger.get_used_requests(target)
            limit = ledger.get_daily_limit(target)
            rem = ledger.get_remaining_requests(target)
            rpm = ledger.get_rpm(target)
            print(f"  Model       : {target}")
            print(f"  Used Today  : {used}")
            print(f"  Daily Limit : {limit}")
            print(f"  Remaining   : {rem}")
            print(f"  RPM Limit   : {rpm} ({ledger.get_pacing_seconds(target):.1f}s spacing)")
        else:
            models = set(list(data.get("models", {}).keys()) + list(data.get("model_configs", {}).keys()))
            if not models:
                models = {"gemini-2.0-flash"}
            for m in sorted(models):
                used = ledger.get_used_requests(m)
                limit = ledger.get_daily_limit(m)
                rem = ledger.get_remaining_requests(m)
                rpm = ledger.get_rpm(m)
                print(f"  Model: {m:<22} Used: {used:<3} Limit: {limit:<3} Remaining: {rem:<3} RPM: {rpm}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
