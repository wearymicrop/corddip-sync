"""基于 Python 标准库 ThreadingHTTPServer 的浸胶数值对齐诊断 HTTP 服务。"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from corddip_sync.peel_accum.contracts import VersionMismatchError
from corddip_sync.pipeline import CordDipPipeline
from corddip_sync.roll_ledger.contracts import BatchPayloadMismatch, LedgerConflictError

REGISTERED_ROUTES = (
    {"method": "GET", "path": "/healthz", "summary": "服务健康探针与账本连接检查"},
    {"method": "GET", "path": "/routes", "summary": "列出全部已注册的诊断 HTTP 接口"},
    {"method": "POST", "path": "/v1/dip/ingest", "summary": "提交浸胶微批并执行归一化、归约、脱层风控与检查点落盘"},
    {"method": "POST", "path": "/v1/dip/reconcile", "summary": "执行五态批不变数值对拍与偏离度核算"},
    {"method": "POST", "path": "/v1/dip/retract", "summary": "登记迟到脱层卷批撤回并失效旧检查点"},
    {"method": "GET", "path": "/v1/dip/ledger/status", "summary": "查询规则版本、最新检查点与隔离卷状态"},
)


class CordDipHttpApp:
    """无框架纯标准库 HTTP 路由器，支持进程内 dispatch 与网络监听双模式。"""

    def __init__(self, pipeline: CordDipPipeline) -> None:
        self.pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                status = self.pipeline.ledger_status()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "corddip-sync",
                    "rule_version": status["rule_version"],
                }

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

            if verb == "GET" and path == "/v1/dip/ledger/status":
                rv = int(query["rule_version"][0]) if "rule_version" in query else None
                return HTTPStatus.OK, self.pipeline.ledger_status(rule_version=rv)

            if verb == "POST" and path == "/v1/dip/ingest":
                payload = self._decode_json(body_bytes)
                batch_id = str(payload.get("batch_id", "")).strip()
                records = payload.get("records")
                if not batch_id or not isinstance(records, list):
                    return HTTPStatus.BAD_REQUEST, {"error": "batch_id and records list are required"}
                rv = int(payload["rule_version"]) if payload.get("rule_version") is not None else None
                mb = int(payload.get("micro_batch_size", 3))
                exp_lock = (
                    int(payload["expected_lock_rev"])
                    if payload.get("expected_lock_rev") is not None
                    else None
                )
                result = self.pipeline.run_batch(
                    batch_id=batch_id,
                    raw_records=records,
                    rule_version=rv,
                    micro_batch_size=mb,
                    expected_lock_rev=exp_lock,
                )
                return HTTPStatus.OK, result

            if verb == "POST" and path == "/v1/dip/reconcile":
                payload = self._decode_json(body_bytes)
                records = payload.get("records")
                if not isinstance(records, list):
                    return HTTPStatus.BAD_REQUEST, {"error": "records list is required"}
                rv = int(payload["rule_version"]) if payload.get("rule_version") is not None else None
                return HTTPStatus.OK, self.pipeline.run_parity_audit(records, rule_version=rv)

            if verb == "POST" and path == "/v1/dip/retract":
                payload = self._decode_json(body_bytes)
                roll_id = str(payload.get("roll_id", "")).strip()
                if not roll_id:
                    return HTTPStatus.BAD_REQUEST, {"error": "roll_id is required"}
                rv = int(payload["rule_version"]) if payload.get("rule_version") is not None else None
                reason = str(payload.get("reason", "late_delamination_retraction"))
                return HTTPStatus.OK, self.pipeline.retract_roll(roll_id, rule_version=rv, reason=reason)

            return HTTPStatus.NOT_FOUND, {"error": f"route not found: {verb} {path}"}
        except BatchPayloadMismatch as exc:
            return HTTPStatus.CONFLICT, {
                "error": str(exc),
                "code": "BATCH_PAYLOAD_MISMATCH",
                "batch_id": exc.batch_id,
                "stored_payload_hash": exc.stored_payload_hash,
                "incoming_payload_hash": exc.incoming_payload_hash,
                "receipt_preserved": True,
            }
        except LedgerConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "LEDGER_CONFLICT"}
        except (ValueError, KeyError, VersionMismatchError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "INVALID_REQUEST"}

    @staticmethod
    def _decode_json(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            return {}
        parsed = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed


def create_http_server(
    pipeline: CordDipPipeline,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    app = CordDipHttpApp(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status_code, payload = app.dispatch(method, self.path, raw)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server
