import json
import os
from pathlib import Path
from typing import Optional, Any
from backend.app.domain.models.evidence import EvidenceRecord, ExecutionResult
from backend.app.domain.models.defect import Defect
from backend.app.infrastructure.storage.hasher import compute_sha256


class EvidenceStore:
    """
    Manages immutable evidence persistence for test executions:
    - turn-by-turn timeline records
    - screenshot captures
    - SHA-256 integrity content hashes
    - defect reports
    """

    def __init__(self, base_dir: str = "evidence"):
        env_ev = os.environ.get("CHATQA_EVIDENCE_DIR")
        if env_ev and (str(base_dir) == "evidence" or str(base_dir).startswith(("evidence/", "evidence\\"))):
            rel_sub = str(base_dir)[len("evidence"):].lstrip("/\\")
            base_dir = str(Path(env_ev) / rel_sub) if rel_sub else env_ev
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def init_execution(self, execution_id: str) -> Path:
        exec_dir = self.base_dir / execution_id
        (exec_dir / "screenshots").mkdir(parents=True, exist_ok=True)
        return exec_dir

    def record_turn(
        self,
        execution_id: str,
        scenario_id: str,
        requirement_id: str,
        turn_id: int,
        timestamp: str,
        actor: str,
        user_message: Optional[str] = None,
        chatbot_response: Optional[str] = None,
        screenshot_bytes: Optional[bytes] = None,
        dom_snapshot: Optional[str] = None,
        evaluation_detail: Optional[dict[str, Any]] = None,
    ) -> EvidenceRecord:
        exec_dir = self.base_dir / execution_id
        screenshot_rel_path: Optional[str] = None

        if screenshot_bytes:
            screenshot_filename = f"turn_{turn_id:03d}_{actor.lower()}.png"
            screenshot_file = exec_dir / "screenshots" / screenshot_filename
            with open(screenshot_file, "wb") as f:
                f.write(screenshot_bytes)
            screenshot_rel_path = str(screenshot_file.as_posix())

        # Prepare payload for hashing
        payload_for_hashing = {
            "execution_id": execution_id,
            "scenario_id": scenario_id,
            "requirement_id": requirement_id,
            "turn_id": turn_id,
            "timestamp": timestamp,
            "actor": actor,
            "user_message": user_message,
            "chatbot_response": chatbot_response,
            "screenshot_hash": compute_sha256(screenshot_bytes) if screenshot_bytes else None,
            "evaluation_detail": evaluation_detail or {},
        }
        content_hash = compute_sha256(payload_for_hashing)

        record = EvidenceRecord(
            execution_id=execution_id,
            scenario_id=scenario_id,
            requirement_id=requirement_id,
            turn_id=turn_id,
            timestamp=timestamp,
            actor=actor,
            user_message=user_message,
            chatbot_response=chatbot_response,
            screenshot_path=screenshot_rel_path,
            dom_snapshot=dom_snapshot,
            evaluation_detail=evaluation_detail or {},
            content_hash_sha256=content_hash,
        )

        # Append to timeline.jsonl
        timeline_file = exec_dir / "timeline.jsonl"
        with open(timeline_file, "a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")

        return record

    def save_defect(self, execution_id: str, defect: Defect) -> Path:
        exec_dir = self.base_dir / execution_id
        defect_file = exec_dir / "defect.json"
        with open(defect_file, "w", encoding="utf-8") as f:
            f.write(defect.model_dump_json(indent=2))
        return defect_file

    def save_summary(self, result: ExecutionResult) -> Path:
        exec_dir = self.base_dir / result.execution_id
        summary_file = exec_dir / "execution_summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            f.write(result.model_dump_json(indent=2))
        return summary_file
