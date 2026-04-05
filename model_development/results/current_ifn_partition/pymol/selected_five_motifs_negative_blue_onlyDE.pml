reinitialize
bg_color white
set ray_opaque_background, off
set cartoon_fancy_helices, 1
set stick_radius, 0.22
set valence, 0

python
from pymol import cmd

def load_and_highlight(obj_name, pdb_path, start_resi, end_resi):
    cmd.load(pdb_path, obj_name)
    cmd.hide('everything', obj_name)
    cmd.show('cartoon', obj_name)
    cmd.color('gray70', obj_name)
    sel = f"{obj_name}_motif"
    cmd.select(sel, f"{obj_name} and resi {start_resi}-{end_resi}")
    cmd.show('sticks', f'{sel} and name CA')
    cmd.show('sticks', f'{sel} and resn ASP+GLU and not name N+CA+C+O')
    cmd.color('black', f'{sel} and name CA')
    cmd.color('blue', f'{sel} and resn ASP+GLU and not name N+CA+C+O')
    cmd.disable(obj_name)

load_and_highlight('P28062_PSMB8', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-P28062-F1-model.pdb', 56, 82)
load_and_highlight('P28065_PSMB9', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-P28065-F1-model.pdb', 1, 30)
load_and_highlight('P40306_PSMB10', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-P40306-F1-model.pdb', 170, 204)
load_and_highlight('P61769_B2M', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-P61769-F1-model.pdb', 56, 90)
load_and_highlight('P27797_CALR', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-P27797-F1-model.pdb', 210, 240)
python end

enable P28062_PSMB8
orient P28062_PSMB8
