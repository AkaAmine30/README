"""patch_flame.py -- shot... : re-tune the flame material inside built shot files (no rebuild)"""
import bpy, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl import ROOT
RAMP = [(0.0, (1.0, 0.62, 0.16)), (0.20, (1.0, 0.40, 0.05)), (0.50, (0.95, 0.18, 0.012)), (0.80, (0.70, 0.07, 0.008)), (1.0, (0.35, 0.02, 0.004))]
for s in sys.argv[sys.argv.index('--') + 1:]:
    bpy.ops.wm.open_mainfile(filepath=f'{ROOT}/build/shot{s}.blend')
    m = bpy.data.materials.get('FlameMat')
    if m is None: print('no flame', s); continue
    for nd in m.node_tree.nodes:
        if nd.bl_idname == 'ShaderNodeValToRGB':
            for e, (p, c) in zip(nd.color_ramp.elements, RAMP): e.position = p; e.color = c + (1,)
        if nd.bl_idname == 'ShaderNodeMath' and nd.operation == 'MULTIPLY' and abs(nd.inputs[1].default_value - 13.0) < 1e-3:
            nd.inputs[1].default_value = 6.0
        if nd.bl_idname == 'ShaderNodeMath' and nd.operation == 'ADD' and abs(nd.inputs[1].default_value - 0.8) < 1e-3:
            nd.inputs[1].default_value = 0.5
    bpy.ops.wm.save_mainfile(compress=True)
    print('PATCHED', s)
