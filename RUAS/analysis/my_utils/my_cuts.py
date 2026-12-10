import numpy as np
import awkward as ak

# Definition of function
def add_truth_branches(truth, zdc_front_z, DebugOpt=False):
    # Adding some branches to truth
    truth['MCParticles.momentum'] = np.sqrt((truth['MCParticles.momentum.x'])**2
                                           +(truth['MCParticles.momentum.y'])**2
                                           +(truth['MCParticles.momentum.z'])**2)
        
    truth['MCParticles.direction.x'] = truth['MCParticles.endpoint.x'] -truth['MCParticles.vertex.x']
    truth['MCParticles.direction.y'] = truth['MCParticles.endpoint.y'] -truth['MCParticles.vertex.y']
    truth['MCParticles.direction.z'] = truth['MCParticles.endpoint.z'] -truth['MCParticles.vertex.z']

    truth['MCParticles.extrapolate.x'] = (truth['MCParticles.vertex.x'] + (zdc_front_z - truth['MCParticles.vertex.z'])/(truth['MCParticles.direction.z']) * (truth['MCParticles.direction.x']))
    truth['MCParticles.extrapolate.y'] = (truth['MCParticles.vertex.y'] + (zdc_front_z - truth['MCParticles.vertex.z'])/(truth['MCParticles.direction.z']) * (truth['MCParticles.direction.y']))

    if DebugOpt:
        print(f'Number of truth events: {len(truth)}')

    return truth

def decode_zdc_cellIDs(zdc):
    # call the decoder functions
    from my_utils import hcal_cellID_decoder, wsi_cellID_decoder
    
    hcal_decoded = hcal_cellID_decoder(zdc['HcalFarForwardZDCHits.cellID'])
    wsi_decoded = wsi_cellID_decoder(zdc['ZDC_WSi_Hits.cellID'])

    # slice is always fixed value, so not used in the following analysis
    zdc['HcalFarForwardZDCHits.system'] = hcal_decoded['system'] - 167 + 1 # 167 is unique ID for HCAL, added 1 to identify HCAL
    zdc['HcalFarForwardZDCHits.layer'] = hcal_decoded['layer']
    # zdc['HcalFarForwardZDCHits.slice'] = hcal_decoded['slice']
    zdc['HcalFarForwardZDCHits.x'] = hcal_decoded['x']
    zdc['HcalFarForwardZDCHits.y'] = hcal_decoded['y']

    # WSi_front
    zdc['ZDC_WSi_Hits.system'] = wsi_decoded['system']
    zdc['ZDC_WSi_Hits.silicon'] = wsi_decoded['silicon']
    zdc['ZDC_WSi_Hits.x'] = wsi_decoded['x']
    zdc['ZDC_WSi_Hits.y'] = wsi_decoded['y']