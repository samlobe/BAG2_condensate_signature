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
    sel = f"{obj_name}_hotspot"
    cmd.select(sel, f"{obj_name} and resi {start_resi}-{end_resi}")
    # Show only CA plus Asp/Glu sidechain sticks within the motif.
    cmd.show('sticks', f'{sel} and name CA')
    cmd.show('sticks', f'{sel} and resn ASP+GLU and not name N+CA+C+O')
    cmd.color('black', f'{sel} and name CA')
    cmd.color('blue', f'{sel} and resn ASP+GLU and not name N+CA+C+O')
    # cmd.color('blue', f'{sel} and resn ASP+GLU and not elem C and not name N+CA+C+O')
    cmd.disable(obj_name)

load_and_highlight('Q9NY33_DPP3', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-Q9NY33-F1-model.pdb', 210, 239)
load_and_highlight('Q01469_FABP5', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-Q01469-F1-model.pdb', 101, 114)
load_and_highlight('P32929_CGL', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-P32929-F1-model.pdb', 230, 259)
load_and_highlight('P78417_GSTO1', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-P78417-F1-model.pdb', 1, 32)
load_and_highlight('Q99497_PARK7', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-Q99497-F1-model.pdb', 38, 68)
load_and_highlight('Q53H96_P5CR3', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-Q53H96-F1-model.pdb', 168, 197)
load_and_highlight('P06744_G6PI', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-P06744-F1-model.pdb', 505, 539)
load_and_highlight('P46926_GNPI1', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-P46926-F1-model.pdb', 46, 70)
load_and_highlight('Q9NQW7_XPP1', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-Q9NQW7-F1-model.pdb', 491, 517)
load_and_highlight('Q7LG56_RIR2B', 'model_development/data/raw/alphafolddb_ifn_partition_structures_le1800/AF-Q7LG56-F1-model.pdb', 50, 80)
python end

enable Q9NY33_DPP3
orient Q9NY33_DPP3
