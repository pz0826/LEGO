# Vendored upstream sources

The repository vendors source code so a normal clone is sufficient. Model weights are not included.

| Component | Upstream | Revision | Local role |
| --- | --- | --- | --- |
| gsplat | `nerfstudio-project/gsplat` | `65042cc501d1cdbefaf1d6f61a9a47575eec8c71` | Modified 2DGS rasterizer |
| MASt3R-SfM | `naver/mast3r`, branch `mast3r_sfm` | `64027e3d603f326e7e1e572b5dd45839bd1a475c` | Reconstruction |
| DUSt3R | `naver/dust3r`, branch `cvpr` | `c9e9336a6ba7c1f1873f9295852cea6dffaf770d` | MASt3R dependency |
| Segment Anything | `pz0826/segment-anything` | `5242ba5d1d46ca48fdce2700e3a680efa8b7dfad` | SAM1 mask generation |
| GLM | `g-truc/glm` | compatible 0.9.9.9 headers | gsplat build dependency |

See each component directory for its license. The original project-wide license does not replace
third-party notices or checkpoint terms.
