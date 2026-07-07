import os

# Read PORT from the environment IN PYTHON — no "$PORT" on any command line, so
# nothing can mis-expand it. Railway injects PORT; default to 8080 otherwise.
bind = "0.0.0.0:" + os.environ.get("PORT", "8080")
workers = 1            # one CLIP model copy -> RAM friendly
threads = 8
timeout = 180
graceful_timeout = 30
