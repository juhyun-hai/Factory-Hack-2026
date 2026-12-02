"""End-to-end verification of FastAPI + WebSocket + LangGraph Step/Pause/Resume + Task routing."""

from __future__ import annotations

import asyncio
import json
import sys
import httpx
import websockets

BASE_HTTP = "http://127.0.0.1:8000"
BASE_WS = "ws://127.0.0.1:8000"


async def main() -> None:
    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. Health & Models & Tasks & Samples
        health = (await client.get(f"{BASE_HTTP}/api/health")).json()
        assert health["status"] == "ok", f"Health failed: {health}"
        tasks = (await client.get(f"{BASE_HTTP}/api/tasks")).json()
        assert len(tasks) == 6, f"Expected 6 tasks, got {len(tasks)}"
        samples = (await client.get(f"{BASE_HTTP}/api/datasets/mudestreda/samples?split=test")).json()
        assert samples["total"] == 56, f"Expected 56 test samples, got {samples['total']}"
        sample_id = samples["samples"][0]["sample_id"]
        print(f"[PASS] API health/tasks/samples verified (test samples={samples['total']}, first={sample_id})")

        # 2. Verify Frontend SPA & Media serving
        spa = await client.get(f"{BASE_HTTP}/")
        assert spa.status_code == 200 and "MfgAgent Studio" in spa.text
        img = await client.get(f"{BASE_HTTP}{samples['samples'][0]['tool_image_url']}")
        assert img.status_code == 200 and len(img.content) > 1000
        print("[PASS] Built React Flow SPA and Mudestreda microscope image serving verified")

        # 3. Verify REAL Step-by-Step Control + WebSocket Streaming on SENSOR_DRIFT_MONITORING (skips Vision FM!)
        resp = (
            await client.post(
                f"{BASE_HTTP}/api/runs",
                json={
                    "sample_id": sample_id,
                    "task_type": "sensor_drift_monitoring",
                    "policy": "agent_adaptive",
                    "step_mode": True,
                    "use_llm_reasoning": False,
                },
            )
        ).json()
        run_id = resp["run_id"]
        print(f"[INFO] Started STEP-MODE run {run_id} (task=sensor_drift_monitoring)")

        waiting_nodes: list[str] = []
        final_run = None

        async with websockets.connect(f"{BASE_WS}/ws/runs/{run_id}") as ws:
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=30.0)
                msg = json.loads(raw)
                run = msg["run"]
                status = run["status"]

                if status == "waiting_step":
                    wn = [nid for nid, n in run["nodes"].items() if n["status"] == "waiting_step"]
                    if wn and (not waiting_nodes or waiting_nodes[-1] != wn[0]):
                        waiting_nodes.append(wn[0])
                        # Step through first 3 nodes one by one, then Resume!
                        if len(waiting_nodes) <= 3:
                            await client.post(
                                f"{BASE_HTTP}/api/runs/{run_id}/control",
                                json={"action": "step"},
                            )
                        else:
                            await client.post(
                                f"{BASE_HTTP}/api/runs/{run_id}/control",
                                json={"action": "resume"},
                            )
                elif status in ("completed", "error"):
                    final_run = run
                    break

        assert final_run is not None and final_run["status"] == "completed"
        assert final_run["fms_called"] == ["ts_fm"], f"Expected only ts_fm, got {final_run['fms_called']}"
        assert final_run["nodes"]["vision_fm"]["status"] == "skipped", "Vision FM must be marked skipped!"
        assert len(waiting_nodes) >= 4, f"Expected real step pauses, got {waiting_nodes}"
        print(
            f"[PASS] Real Step+Resume control & dynamic routing verified! "
            f"Paused before nodes={waiting_nodes} | FMs called={final_run['fms_called']} | "
            f"vision_fm={final_run['nodes']['vision_fm']['status']}"
        )

        # 4. Verify VISUAL_FLANK_INSPECTION skips Time-Series FM!
        r2 = (
            await client.post(
                f"{BASE_HTTP}/api/runs",
                json={
                    "sample_id": sample_id,
                    "task_type": "visual_flank_inspection",
                    "policy": "agent_adaptive",
                    "step_mode": False,
                    "use_llm_reasoning": False,
                },
            )
        ).json()
        run_id2 = r2["run_id"]
        async with websockets.connect(f"{BASE_WS}/ws/runs/{run_id2}") as ws:
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30.0))
                if msg["run"]["status"] in ("completed", "error"):
                    final2 = msg["run"]
                    break
        assert final2["fms_called"] == ["vision_fm"]
        assert final2["nodes"]["ts_fm"]["status"] == "skipped"
        print(
            f"[PASS] Visual inspection dynamic routing verified! "
            f"FMs called={final2['fms_called']} | ts_fm={final2['nodes']['ts_fm']['status']}"
        )

        # 5. Verify Run History & Benchmark endpoints
        hist = (await client.get(f"{BASE_HTTP}/api/runs")).json()
        bench = (await client.get(f"{BASE_HTTP}/api/benchmarks/latest")).json()
        assert len(hist) >= 2
        assert "experiments" in bench
        print(f"[PASS] Run history ({len(hist)} runs) and Benchmark API verified!")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print("E2E FAILED:", exc, file=sys.stderr)
        raise
