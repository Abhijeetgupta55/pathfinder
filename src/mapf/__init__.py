"""Multi-agent path finding in warehouse grids.

Coordinate convention
---------------------
Every coordinate that crosses a module boundary is a map-local ``(row, col)``
pair with the origin at the top-left of the map as written in the ``.map`` file.

pogema internally pads its grid with an artificial border of width ``obs_radius``
and offsets every position by that amount.  :mod:`mapf.env.scenario` strips that
padding at the boundary (via pogema's ``ignore_borders=True``), so no other
module ever sees padded coordinates.
"""

__version__ = "0.1.0"
