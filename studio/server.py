"""Inkling Keys Studio server: serves the studio page and runs Inkling jobs on Kaggle.

    python3 -I studio/server.py [port]      ->  http://localhost:8790

Hand tracking, press detection and the per-press letter guesses all run in the browser. This server only
  * saves takes to studio/takes/ (frames, key events, guesses) for later analysis, and
  * sends letter guesses to the fine-tuned Inkling on Kaggle (kaggle/infer.py) and polls for the answers.
Needs the kaggle CLI logged in, and the datasets from `kaggle/launch.sh push` and `kaggle/launch.sh adapter`.
"""
import base64, json, os, re, shutil, subprocess, sys, tempfile, threading, time
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
TAKES = os.path.join(HERE, "takes"); os.makedirs(TAKES, exist_ok=True)
USER = json.load(open(os.path.expanduser("~/.kaggle/credentials.json")))["username"]
KERNEL = f"{USER}/inkling-keys-studio"
JOB = {"state": "idle", "items": [], "answers": {}, "message": "", "pushed_at": None, "seen_running": False, "log": ""}
LOCK = threading.Lock()


def kaggle(*args, timeout=180):
    p = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
    return p.returncode, "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "outdated" not in l)


def push(items):
    d = tempfile.mkdtemp(prefix="inkling-studio-")
    src = open(os.path.join(ROOT, "kaggle", "infer.py")).read()
    jobs = base64.b64encode(json.dumps([{"id": i["id"], "g1": i["g1"]} for i in items]).encode()).decode()
    open(os.path.join(d, "infer.py"), "w").write(src.replace("__JOBS_B64__", jobs))
    json.dump({"id": KERNEL, "title": "inkling-keys-studio", "code_file": "infer.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{USER}/inkling-keys-data", f"{USER}/inkling-keys-adapter"],
               "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"))
    code, out = kaggle("kernels", "push", "-p", d)
    shutil.rmtree(d, ignore_errors=True)
    return code == 0 and "error" not in out.lower(), out.strip()


def poll():
    # Runs while a job is active: status every 30 s; on completion download answers.json and check it's ours.
    while True:
        time.sleep(30)
        with LOCK:
            if JOB["state"] not in ("QUEUED", "RUNNING", "pushed"): return
        _, out = kaggle("kernels", "status", KERNEL)
        m = re.search(r"KernelWorkerStatus\.(\w+)", out); st = m.group(1) if m else "UNKNOWN"
        _, logs = kaggle("kernels", "logs", KERNEL)
        tail = re.findall(r"\[\s*[\d.]+m\][^\"\\]*", logs)[-6:]
        with LOCK:
            JOB["log"] = "\n".join(tail)
            if st in ("QUEUED", "RUNNING"):
                JOB["state"] = st; JOB["seen_running"] |= st == "RUNNING"; continue
            if st == "COMPLETE":
                d = tempfile.mkdtemp(prefix="inkling-out-")
                kaggle("kernels", "output", KERNEL, "-p", d, timeout=600)
                f = os.path.join(d, "answers.json")
                ans = json.load(open(f)) if os.path.exists(f) else {}
                shutil.rmtree(d, ignore_errors=True)
                if all(i["id"] in ans for i in JOB["items"]):
                    JOB.update(state="COMPLETE", answers=ans, message="Inkling answered.")
                    for i in JOB["items"]: save_answer(i["id"], ans[i["id"]])
                    return
                if not JOB["seen_running"] and time.time() - JOB["pushed_at"] < 900: continue  # stale status from a previous run
                JOB.update(state="ERROR", message="Kernel finished without answers for these takes. See its log on Kaggle.")
                return
            if st in ("ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"):
                JOB.update(state="ERROR", message=f"Kaggle kernel {st.lower()}. Log tail:\n" + JOB["log"]); return


def save_answer(tid, text):
    p = os.path.join(TAKES, f"{tid}.json")
    if os.path.exists(p):
        t = json.load(open(p)); t["inkling"] = text; json.dump(t, open(p, "w"))


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=HERE, **k)
    def log_message(self, *a): pass
    def end_headers(self):
        self.send_header("Cache-Control", "no-store"); super().end_headers()

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def body(self):
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

    def do_GET(self):
        if self.path == "/api/inkling":
            with LOCK: return self.send_json({k: JOB[k] for k in ("state", "items", "answers", "message", "log", "pushed_at")})
        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/takes":
            t = self.body(); tid = re.sub(r"[^\w-]", "", str(t.get("id", "")))[:40] or str(int(time.time() * 1000))
            json.dump(t, open(os.path.join(TAKES, f"{tid}.json"), "w")); return self.send_json({"id": tid})
        if self.path == "/api/inkling":
            items = [i for i in self.body().get("items", []) if i.get("id") and isinstance(i.get("g1"), str)]
            if not items: return self.send_json({"error": "no takes to send"}, 400)
            with LOCK:
                if JOB["state"] in ("pushed", "QUEUED", "RUNNING"):
                    return self.send_json({"error": "An Inkling job is already running on Kaggle. Wait for it to finish."}, 409)
            ok, out = push(items)
            with LOCK:
                if not ok:
                    JOB.update(state="ERROR", message="Kaggle refused the job: " + out, items=items); return self.send_json({"error": out}, 502)
                JOB.update(state="pushed", items=items, answers={}, message=out, pushed_at=time.time(), seen_running=False, log="")
            threading.Thread(target=poll, daemon=True).start()
            return self.send_json({"ok": True, "message": out})
        self.send_error(404)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8790
    print(f"Inkling Keys Studio on http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
