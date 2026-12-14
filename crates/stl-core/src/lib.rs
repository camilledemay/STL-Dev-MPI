//! HEALPix geometry and block-wise kernels of the pyramidal
//! scattering-covariance engine (no MPI, `f64`).
//!
//! Geometry is computed on the fly for each domain (block plus halo); the
//! synthesis engine keeps a bounded cache of block geometries between
//! sweeps and evaluations (`STL_GEOMETRY_CACHE_MB`).  Every module is a port of an STL-Dev
//! reference (`STL_main/TorchGeometry.py`, `LocalGeometry.py`) and is
//! tested against fixtures dumped from it (`tools/dump_reference.py`).

#![warn(missing_docs)]

pub mod aligned;
pub mod conv;
pub mod decimation;
pub mod dia;
pub mod engine;
pub mod healpix;
pub mod lbfgs;
pub mod local;
pub mod neighbours;
pub mod plan;
pub mod planar;
pub mod precond;
pub mod sht;
pub mod stencil;
pub mod wavelet;
