# definitions.py

# Colors for plotting
plot_color = {
    'gamma': 'darkorange',
    'neutron': 'red',
    'lambda': 'green'
}

truth_branches = [
    'MCParticles.mass',
    'MCParticles.momentum.x', 'MCParticles.momentum.y', 'MCParticles.momentum.z',
    'MCParticles.endpoint.x', 'MCParticles.endpoint.y', 'MCParticles.endpoint.z',
    'MCParticles.vertex.x', 'MCParticles.vertex.y', 'MCParticles.vertex.z',
    'MCParticles.generatorStatus',
    'MCParticles.PDG',
    'MCParticles.simulatorStatus',
    'MCParticles.charge',
    'MCParticles.time',
    'MCParticles.momentumAtEndpoint.x', 'MCParticles.momentumAtEndpoint.y', 'MCParticles.momentumAtEndpoint.z',
    'MCParticles.spin.x', 'MCParticles.spin.y', 'MCParticles.spin.z',
    'MCParticles.colorFlow.a', 'MCParticles.colorFlow.b',
    'MCParticles.parents_begin', 'MCParticles.parents_end', 'MCParticles.daughters_begin', 'MCParticles.daughters_end',
]

zdc_branches = [
    'ZDC_WSi_Hits.cellID', 
    'ZDC_WSi_Hits.eDep', 
    'ZDC_WSi_Hits.time', 
    'ZDC_WSi_Hits.position.x',
    'ZDC_WSi_Hits.position.y',
    'ZDC_WSi_Hits.position.z', 
    'HcalFarForwardZDCHits.cellID', 
    'HcalFarForwardZDCHits.eDep', 
    'HcalFarForwardZDCHits.time', 
    'HcalFarForwardZDCHits.position.x',
    'HcalFarForwardZDCHits.position.y',
    'HcalFarForwardZDCHits.position.z', 
]

pixel_layers = [1, 7, 13]
pad_layers = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12]
hcal_layers = list(range(1,65))

target_pdg_lambda = [22, 22, 111, 2112]
target_pdg_photon = [22]
target_pdg_neutron = [2112]
target_pdg_pi0 = [22, 22]

# Definition of configuration for plots
plot_config = {
    'ZDC_WSi_Hits.cellID': {
        'bins': 100,
        'range': [0, 1000],
        'xlabel': ' WSi cellID',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    }, 
    'ZDC_WSi_Hits.eDep': {
        'bins': 100,
        'range': [0, 0.1],
        'range_sum': [0, 1.0],
        'xlabel': 'Wsi Edep [MeV]',
        'ylabel': 'Entries/bin',
        'yscale': 'log'
    }, 
    'ZDC_WSi_Hits.time': {
        'bins': 1000,
        'range': [118, 120],
        'xlabel': 'WSi time [ns]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    }, 
    'ZDC_WSi_Hits.time_corrected': {
        'bins': 1000,
        'range': [115., 120.],
        'xlabel': 'corrected WSi time [ns]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    }, 
    'ZDC_WSi_Hits.position.x': {
        'bins': 60,
        'range': [-1200, -600],
        'xlabel': 'WSi X [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'ZDC_WSi_Hits.position.y': {
        'bins': 60,
        'range': [-300, 300],
        'xlabel': 'WSi Y [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'ZDC_WSi_Hits.position.z': {
        'bins': 60,
        'range': [35500, 35800],
        'xlabel': 'WSi Z [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    }, 
    'ZDC_WSi_Hits.x': {
        'bins': 120,
        'range': [-600, 600],
        'xlabel': 'WSi X [index]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'ZDC_WSi_Hits.y': {
        'bins': 120,
        'range': [-600, 600],
        'xlabel': 'WSi Y [index]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'ZDC_WSi_Hits.silicon': {
        'bins': 12,
        'range': [1, 13],
        'xlabel': 'WSi Z [index]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'HcalFarForwardZDCHits.cellID': {
        'bins': 100,
        'range': [0, 1000],
        'xlabel': 'HCal cellID',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    }, 
    'HcalFarForwardZDCHits.eDep': {
        'bins': 100,
        'range': [0, 0.1],
        'range_sum': [0, 1.0],
        'xlabel': 'HCal Edep [MeV]',
        'ylabel': 'Entries/bin',
        'yscale': 'log'
    }, 
    'HcalFarForwardZDCHits.time': {
        'bins': 1000,
        'range': [115, 125],
        'xlabel': 'HCal time [ns]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    }, 
    'HcalFarForwardZDCHits.time_corrected': {
        'bins': 1000,
        'range': [115., 120.],
        'xlabel': 'HCal time [ns]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    }, 
    'HcalFarForwardZDCHits.position.x': {
        'bins': 20,
        'range': [-1200., -600.],
        'xlabel': 'HCal X [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'log'
    },
    'HcalFarForwardZDCHits.position.y': {
        'bins': 20,
        'range': [-300., 300.],
        'xlabel': 'HCal Y [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'log'
    },
    'HcalFarForwardZDCHits.position.z': {
        'bins': 200,
        'range': [35500, 37500],
        'xlabel': 'HCal Z [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'log'
    },
    'HcalFarForwardZDCHits.x': {
        'bins': 20,
        'range': [-10., 10.],
        'xlabel': 'HCal X [index]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'HcalFarForwardZDCHits.y': {
        'bins': 20,
        'range': [-10., 10.],
        'xlabel': 'HCal Y [index]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'HcalFarForwardZDCHits.layer': {
        'bins': 64,
        'range': [0, 64],
        'xlabel': 'HCal Layer (Z) [index]',
        
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.mass': {
        'bins': 100,
        'range': [0, 10],
        'xlabel': 'Mass [GeV/c²]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.momentum.x': {
        'bins': 100,
        'range': [-100, 100],
        'xlabel': 'Momentum x [GeV/c]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.momentum.y': {
        'bins': 100,
        'range': [-100, 100],
        'xlabel': 'Momentum y [GeV/c]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.momentum.z': {
        'bins': 100,
        'range': [-100, 100],
        'xlabel': 'Momentum z [GeV/c]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.endpoint.x': {
        'bins': 100,
        'range': [-1000, 1000],
        'xlabel': 'Endpoint x [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.endpoint.y': {
        'bins': 100,
        'range': [-1000, 1000],
        'xlabel': 'Endpoint y [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.endpoint.z': {
        'bins': 100,
        'range': [0, 40000],
        'xlabel': 'Endpoint z [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.vertex.x': {
        'bins': 100,
        'range': [-1000, 1000],
        'xlabel': 'Vertex x [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.vertex.y': {
        'bins': 100,
        'range': [-1000, 1000],
        'xlabel': 'Vertex y [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.vertex.z': {
        'bins': 100,
        'range': [-3000, 3000],
        'xlabel': 'Vertex z [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.generatorStatus': {
        'bins': 100,
        'range': [0, 10],
        'xlabel': 'Generator status',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.PDG': {
        'bins': 100,
        'range': [-5000, 5000],
        'xlabel': 'PDG ID',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.simulatorStatus': {
        'bins': 100,
        'range': [0, 10],
        'xlabel': 'Simulator status',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.charge': {
        'bins': 100,
        'range': [-2, 2],
        'xlabel': 'Charge [e]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.time': {
        'bins': 100,
        'range': [0, 100],
        'xlabel': 'Time [ns]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.momentumAtEndpoint.x': {
        'bins': 100,
        'range': [-100, 100],
        'xlabel': 'Momentum at endpoint x [GeV/c]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.momentumAtEndpoint.y': {
        'bins': 100,
        'range': [-100, 100],
        'xlabel': 'Momentum at endpoint y [GeV/c]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.momentumAtEndpoint.z': {
        'bins': 100,
        'range': [-100, 100],
        'xlabel': 'Momentum at endpoint z [GeV/c]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.spin.x': {
        'bins': 100,
        'range': [-1, 1],
        'xlabel': 'Spin x',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.spin.y': {
        'bins': 100,
        'range': [-1, 1],
        'xlabel': 'Spin y',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.spin.z': {
        'bins': 100,
        'range': [-1, 1],
        'xlabel': 'Spin z',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.colorFlow.a': {
        'bins': 100,
        'range': [0, 1000],
        'xlabel': 'Color flow a',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.colorFlow.b': {
        'bins': 100,
        'range': [0, 1000],
        'xlabel': 'Color flow b',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.parents_begin': {
        'bins': 100,
        'range': [0, 100],
        'xlabel': 'Parents begin index',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.parents_end': {
        'bins': 100,
        'range': [0, 100],
        'xlabel': 'Parents end index',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.daughters_begin': {
        'bins': 100,
        'range': [0, 100],
        'xlabel': 'Daughters begin index',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.daughters_end': {
        'bins': 100,
        'range': [0, 100],
        'xlabel': 'Daughters end index',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.distance_from_SV': {
        'bins': 100,
        'range': [0, 1000],
        'xlabel': 'Distance from SV [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.momentum': {
        'bins': 150,
        'range': [0, 300],
        'xlabel': 'Momentum [GeV/c]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.direction.x': {
        'bins': 100,
        'range': [-1, 1],
        'xlabel': 'Direction x',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.direction.y': {
        'bins': 100,
        'range': [-1, 1],
        'xlabel': 'Direction y',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.direction.z': {
        'bins': 100,
        'range': [-1, 1],
        'xlabel': 'Direction z',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.extrapolate.x': {
        'bins': 100,
        'range': [-1200, -600],
        'xlabel': 'Extrapolate x [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    },
    'MCParticles.extrapolate.y': {
        'bins': 100,
        'range': [-300, 300],
        'xlabel': 'Extrapolate y [mm]',
        'ylabel': 'Entries/bin',
        'yscale': 'linear'
    }
}
