import os

# Read the port from the environment IN PYTHON, so there is no "$PORT" on the
# command line to (mis)expand. Railway injects PORT; default 8080 otherwise.
bind = "0.0.0.0:" + os.environ.get("PORT", "8080")
workers = 1          # one CLIP model copy -> RAM friendly
threads = 8
timeout = 180
graceful_timeout = 30
