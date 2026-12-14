# Keep the same branches as the Python candidate. Specialize the list
# iterators, dictionary lookups and result buffers in the included methods.
cdef dict _CATEGORIES
cdef tuple _REMOVABLE
include "world_methods.py"
