import os

# Settings require APP_ENV; tests run as the read-only dev environment unless told otherwise.
os.environ.setdefault("APP_ENV", "dev")
