import gmsh
import sys

mesh_file = "hepatic_lobule_multisurface.msh"

gmsh.initialize()
gmsh.open(mesh_file)

print("\n" + "=" * 60)
print("MESH VERIFICATION")
print("=" * 60)

print("\nPhysical groups:")

for dim, tag in gmsh.model.getPhysicalGroups():
    name = gmsh.model.getPhysicalName(dim, tag)
    entities = gmsh.model.getEntitiesForPhysicalGroup(dim, tag)

    print(
        f"  dim={dim}  tag={tag:<3} "
        f"{name:<35} entities={list(entities)}"
    )

print("\nGeometric entities:")

for dim in [0, 1, 2]:
    entities = gmsh.model.getEntities(dim)
    print(f"  Dimension {dim}: {len(entities)} entities")

print("\nElement counts:")

for dim in [1, 2]:
    types, element_tags, _ = gmsh.model.mesh.getElements(dim)

    total = sum(len(tags) for tags in element_tags)

    print(f"  Dimension {dim}: {total} elements")

print("\n" + "=" * 60)

gmsh.finalize()
