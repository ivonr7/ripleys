# Fast Ripleys Computation

Ripleys K-Function is a common spatial analysis metric that 
indicates clustering. This is a fast implementation in python
leveraging numba and numpy

# Function Coverage 


| Function |  2D | 3D | ND |
| -------------- | -------------- |-------------- |-------------- |
| K-function | Yes | Yes | Yes |
| L-Function | Yes | Yes | No |
| H-Function | No | No | No |
| K-Cross | Yes | Yes | Yes |



# Installation
Use either:

```
pip install -e .
```

```
uv sync

```

# Usage 

```python
from ripleys_cross.ripleys import k_func 
import numpy as np 
pc1 = np.random.normal(size = (100, 2))
radii = np.linspace(0,3, 1000)
k_mat = k_func(pc1,pc1, radii)
```


# Benchmarking

For this I generated 2 point cloud in 2D with varying dimensions like the plot below.

![pointcloud](assets/points.png)

Using the K function and other helper utilities I could compute the K, L and H functions for both point clouds.

![functions](assets/functions.png)

finally I recomputed the K-Function for [100, 1000, 10 000, 100 000, 1 000 000, 2 000 000, 3 000 000] points in 2D. I stopped 
at 3 million because I could no longer fit the return matrix into memory. The results are below

![benchmark](assets/timing.png)



