"""Allow ``python -m mapf`` as a synonym for ``python -m mapf.run``."""

from mapf.run import main

if __name__ == "__main__":
    raise SystemExit(main())
