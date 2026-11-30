import sys

from .app import main

# Evita UnicodeEncodeError (setas, acentos) quando a saída é redirecionada em cp1252.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(errors="replace")
    except AttributeError:
        pass

sys.exit(main())
