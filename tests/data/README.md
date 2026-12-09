# Geometry regression data

`legacy_naca0012_points.csv` contains the unique surface endpoints extracted
from `legacy/nacageom.mat` at commit `d6b1fd2dc322c385ddc3391369369baa751d6e38`.
The original file has SHA-256 `bfea16dfa078f180e4057093d2856467c1af1c492693b24baf16e78319a73bf1`.
The original MATLAB file and scripts remain on the `matlab` branch.

The CSV preserves the geometry check without keeping MATLAB files or requiring
SciPy to read a MATLAB binary in the Python branch. Coordinates use 17
significant digits. The original surface-polynomial assertions are unchanged.
