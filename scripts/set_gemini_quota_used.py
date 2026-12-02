"""
Set Gemini Quota Used Count — CLI and Dashboard utility.
Allows setting today's used count per model (e.g. copied from Google AI Studio).

Usage:
  python scripts/set_gemini_quota_used.py gemini-2.5-flash 7
  python scripts/set_gemini_quota_used.py 7  (defaults to gemini-2.5-flash)
"""
import sys
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.application.harness.quota_ledger import global_quota_ledger


def main():
    parser = argparse.ArgumentParser(description="Set today's used count in the Gemini quota ledger.")
    parser.add_argument("model_or_count", help="Model name (e.g. gemini-2.5-flash) OR integer count if only 1 argument provided")
    parser.add_argument("count", nargs="?", default=None, help="Integer count if model is specified as first argument")

    args = parser.parse_args()

    if args.count is None:
        try:
            count = int(args.model_or_count)
            model = "gemini-2.5-flash"
        except ValueError:
            print(f"Error: Single argument must be an integer count (e.g. 'python scripts/set_gemini_quota_used.py 5'). Got '{args.model_or_count}'.")
            sys.exit(1)
    else:
        model = args.model_or_count
        try:
            count = int(args.count)
        except ValueError:
            print(f"Error: Count must be an integer. Got '{args.count}'.")
            sys.exit(1)

    updated = global_quota_ledger.set_used_requests(model, count)
    rem = global_quota_ledger.get_remaining_requests(model)
    limit = global_quota_ledger.get_daily_limit(model)
    pacific_day = global_quota_ledger.get_current_pacific_day()

    print(f"\n[QUOTA LEDGER] Successfully updated '{model}':")
    print(f"  Used Today  : {updated}")
    print(f"  Daily Limit : {limit}")
    print(f"  Remaining   : {rem}/{limit}")
    print(f"  Pacific Date: {pacific_day}\n")


if __name__ == "__main__":
    main()
