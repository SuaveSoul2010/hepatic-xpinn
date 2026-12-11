import dolfinx
from dolfinx.io import gmsh as gmshio
from mpi4py import MPI

mesh_data = gmshio.read_from_msh(
    "hepatic_lobule_multisurface.msh", 
    MPI.COMM_WORLD, 
    rank=0, 
    gdim=2
)

mesh = mesh_data.mesh
cell_tags = mesh_data.cell_tags
facet_tags = mesh_data.facet_tags

num_cells = mesh.topology.index_map(mesh.topology.dim).size_local
num_facets = mesh.topology.index_map(mesh.topology.dim - 1).size_local

print("Mesh successfully loaded into FEniCSx!")
print(f" - Total 2D cells (triangles): {num_cells}")
print(f" - Total 1D facets (edges):     {num_facets}")
