from contextlib import contextmanager
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


class VerificationDatabase:
    """
    Lightweight SQLite persistence layer for VERIFACT AI verification reports.
    Stores metadata, structured JSON reports, and references to uploaded image artifacts.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def init_db(self) -> None:
        """Initializes SQLite tables and indexes if absent (non-destructive)."""
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS verifications (
                        id TEXT PRIMARY KEY,
                        verification_type TEXT NOT NULL,
                        title TEXT NOT NULL,
                        submitted_input TEXT,
                        verdict TEXT NOT NULL,
                        predicted_class TEXT,
                        confidence REAL,
                        language TEXT,
                        original_image_path TEXT,
                        ela_image_path TEXT,
                        report_json TEXT NOT NULL,
                        processing_time REAL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_verif_created_at ON verifications(created_at DESC)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_verif_type ON verifications(verification_type)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_verif_verdict ON verifications(verdict)"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS media_hashes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        verification_id TEXT NOT NULL,
                        perceptual_hash TEXT NOT NULL,
                        filename TEXT,
                        claim_text TEXT,
                        verdict TEXT,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_media_phash ON media_hashes(perceptual_hash)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_media_verif_id ON media_hashes(verification_id)"
                )
                conn.commit()

    def save_verification(
        self,
        verification_id: str,
        verification_type: str,
        title: str,
        submitted_input: str,
        verdict: str,
        predicted_class: str,
        confidence: Optional[float],
        language: Optional[str],
        processing_time: float,
        created_at: str,
        report: Dict[str, Any],
        original_image_file: Optional[str] = None,
        ela_image_file: Optional[str] = None,
    ) -> None:
        """Persists a complete verification record and full report JSON."""
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO verifications (
                        id, verification_type, title, submitted_input, verdict,
                        predicted_class, confidence, language, original_image_path,
                        ela_image_path, report_json, processing_time, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        verification_id,
                        verification_type,
                        title,
                        submitted_input,
                        verdict,
                        predicted_class,
                        confidence,
                        language,
                        original_image_file,
                        ela_image_file,
                        json.dumps(report, ensure_ascii=False),
                        processing_time,
                        created_at,
                    ),
                )
                conn.commit()

    def list_verifications(
        self,
        verification_type: Optional[str] = None,
        status: Optional[str] = None,
        query: Optional[str] = None,
        page: int = 1,
        page_size: int = 8,
    ) -> Dict[str, Any]:
        """Returns filtered, paginated verification history summaries."""
        page = max(1, int(page))
        page_size = max(1, min(50, int(page_size)))

        clauses: List[str] = []
        params: List[Any] = []

        if verification_type and verification_type.lower() not in ("all", ""):
            clauses.append("LOWER(verification_type) = ?")
            params.append(verification_type.lower().strip())

        if status and status.lower() not in ("all", ""):
            st_upper = status.upper().strip()
            if st_upper == "UNVERIFIED":
                clauses.append("UPPER(verdict) IN ('UNVERIFIED', 'INCONCLUSIVE')")
            else:
                clauses.append("UPPER(verdict) = ?")
                params.append(st_upper)

        if query and query.strip():
            like_val = f"%{query.strip()}%"
            clauses.append("(title LIKE ? OR submitted_input LIKE ?)")
            params.extend([like_val, like_val])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock:
            with self._connect() as conn:
                count_row = conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM verifications {where_sql}",
                    tuple(params),
                ).fetchone()
                total = int(count_row["cnt"]) if count_row else 0

                offset = (page - 1) * page_size
                rows = conn.execute(
                    f"""
                    SELECT id, verification_type, title, submitted_input, verdict,
                           predicted_class, confidence, language, original_image_path,
                           ela_image_path, processing_time, created_at
                    FROM verifications
                    {where_sql}
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    tuple(params + [page_size, offset]),
                ).fetchall()

        items = [dict(r) for r in rows]
        total_pages = max(1, (total + page_size - 1) // page_size)
        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    def get_verification(self, verification_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves full stored verification report by ID."""
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM verifications WHERE id = ?",
                    (verification_id,),
                ).fetchone()

        if not row:
            return None

        try:
            report = json.loads(row["report_json"])
        except Exception:
            report = {}

        return {
            "id": row["id"],
            "verification_type": row["verification_type"],
            "title": row["title"],
            "submitted_input": row["submitted_input"],
            "verdict": row["verdict"],
            "predicted_class": row["predicted_class"],
            "confidence": row["confidence"],
            "language": row["language"],
            "original_image_path": row["original_image_path"],
            "ela_image_path": row["ela_image_path"],
            "processing_time": row["processing_time"],
            "created_at": row["created_at"],
            "report": report,
        }

    def delete_verification(self, verification_id: str) -> Tuple[bool, List[str]]:
        """Deletes a verification record and returns any linked filenames for cleanup."""
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT original_image_path, ela_image_path FROM verifications WHERE id = ?",
                    (verification_id,),
                ).fetchone()
                if not row:
                    return False, []

                files = [f for f in (row["original_image_path"], row["ela_image_path"]) if f]
                conn.execute("DELETE FROM media_hashes WHERE verification_id = ?", (verification_id,))
                conn.execute("DELETE FROM verifications WHERE id = ?", (verification_id,))
                conn.commit()
                return True, files

    def save_media_hash(
        self,
        verification_id: str,
        perceptual_hash: str,
        filename: Optional[str],
        claim_text: Optional[str],
        verdict: str,
        created_at: str,
    ) -> None:
        """Stores a perceptual hash (dHash) for offline recycled/duplicate image matching."""
        if not perceptual_hash:
            return
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO media_hashes (
                        verification_id, perceptual_hash, filename, claim_text, verdict, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        verification_id,
                        perceptual_hash,
                        filename,
                        (claim_text or "")[:500] if claim_text else None,
                        verdict,
                        created_at,
                    ),
                )
                conn.commit()

    def find_similar_media_hashes(
        self,
        perceptual_hash: str,
        max_distance: int = 10,
        exclude_verification_id: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Finds previously analyzed images within a Hamming distance threshold."""
        if not perceptual_hash:
            return []
        try:
            target_int = int(perceptual_hash, 16)
        except ValueError:
            return []

        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT verification_id, perceptual_hash, filename, claim_text, verdict, created_at
                    FROM media_hashes
                    ORDER BY created_at DESC
                    LIMIT 500
                    """
                ).fetchall()

        matches: List[Dict[str, Any]] = []
        for row in rows:
            if exclude_verification_id and row["verification_id"] == exclude_verification_id:
                continue
            try:
                other_int = int(row["perceptual_hash"], 16)
            except ValueError:
                continue
            dist = (target_int ^ other_int).bit_count()
            if dist <= max_distance:
                similarity = round(max(0.0, (1.0 - (dist / 64.0)) * 100.0), 1)
                matches.append({
                    "verification_id": row["verification_id"],
                    "filename": row["filename"],
                    "claim_text": row["claim_text"],
                    "verdict": row["verdict"],
                    "created_at": row["created_at"],
                    "hamming_distance": dist,
                    "similarity_percent": similarity,
                })

        matches.sort(key=lambda item: (item["hamming_distance"], item["created_at"]))
        return matches[:limit]

    def clear_all(self) -> List[str]:
        """Removes all stored verification records and returns filenames for cleanup."""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT original_image_path, ela_image_path FROM verifications"
                ).fetchall()
                files: List[str] = []
                for row in rows:
                    if row["original_image_path"]:
                        files.append(row["original_image_path"])
                    if row["ela_image_path"]:
                        files.append(row["ela_image_path"])
                conn.execute("DELETE FROM media_hashes")
                conn.execute("DELETE FROM verifications")
                conn.commit()
                return files
