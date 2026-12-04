import awkward as ak
import numpy as np
import matplotlib.pyplot as plt

# Decode cell IDs for Ecal and Hcal
# Based on the provided cellID structures in xml files
def hcal_cellID_decoder(cellID):
    system = (cellID >> 0) & 0xFF
    layer  = (cellID >> 8) & 0xFF
    slice_ = (cellID >> 16) & 0xFFFF # 5 + 11 bits
    x_raw  = (cellID >> 32) & 0xFFFF
    y_raw  = (cellID >> 48) & 0xFFFF

    # Signed conversion
    x = ak.where(x_raw >= 0x8000, ak.values_astype(x_raw, 'int64') - 0x10000, ak.values_astype(x_raw, 'int64'))
    y = ak.where(y_raw >= 0x8000, ak.values_astype(y_raw, 'int64') - 0x10000, ak.values_astype(y_raw, 'int64'))

    return {
        'system': system,
        'layer': layer,
        'slice': slice_,
        'x': x,
        'y': y
    }

def ecal_cellID_decoder(cellID):
    # Note; crystal//20 -> x, crystall%20 -> y
    # Note; <id>system:8,module:2,crystal:12</id>
    return {
        'system':  (cellID >> 0) & 0xFF,
        'module':  (cellID >> 8) & 0x3,
        'crystal': (cellID >> 10) & 0xFFF
    }

def wsi_cellID_decoder(cellID):
    # Note; <id>system:8,silicon:6,x:24:-12,y:-12</id>
    system  = (cellID >> 0) & 0xFF    # 8 bits
    silicon = (cellID >> 8) & 0xFFFF  # 6 + 10 bits
    x_raw   = (cellID >> 24) & 0xFFF  # 12 bits
    y_raw   = (cellID >> 36) & 0xFFF  # 12 bits

    # Signed conversion for 12-bit values
    x = ak.where(x_raw >= 0x800,
                 ak.values_astype(x_raw, 'int64') - 0x1000,
                 ak.values_astype(x_raw, 'int64'))

    y = ak.where(y_raw >= 0x800,
                 ak.values_astype(y_raw, 'int64') - 0x1000,
                 ak.values_astype(y_raw, 'int64'))

    return {
        'system': system,
        'silicon': silicon,
        'x': x,
        'y': y
    }

def wsi_front_cellID_decoder(cellID):
    # Note; <id>system:8,silicon:6,x:24:-12,y:-12</id>
    system  = (cellID >> 0) & 0xFF    # 8 bits
    silicon = (cellID >> 8) & 0xFFFF  # 6 + 10 bits
    x_raw   = (cellID >> 24) & 0xFFF  # 12 bits
    y_raw   = (cellID >> 36) & 0xFFF  # 12 bits

    # Signed conversion for 12-bit values
    x = ak.where(x_raw >= 0x800,
                 ak.values_astype(x_raw, 'int64') - 0x1000,
                 ak.values_astype(x_raw, 'int64'))

    y = ak.where(y_raw >= 0x800,
                 ak.values_astype(y_raw, 'int64') - 0x1000,
                 ak.values_astype(y_raw, 'int64'))

    return {
        'system': system,
        'silicon': silicon,
        'x': x,
        'y': y
    }

def wsi_back_cellID_decoder(cellID):
    # Note; <id>system:8,silicon:6,x:24:-12,y:-12</id>
    system  = (cellID >> 0) & 0xFF    # 8 bits
    silicon = (cellID >> 8) & 0xFFFF  # 6 + 10 bits
    x_raw   = (cellID >> 24) & 0xFFF  # 12 bits
    y_raw   = (cellID >> 36) & 0xFFF  # 12 bits

    # Signed conversion for 12-bit values
    x = ak.where(x_raw >= 0x800,
                 ak.values_astype(x_raw, 'int64') - 0x1000,
                 ak.values_astype(x_raw, 'int64'))

    y = ak.where(y_raw >= 0x800,
                 ak.values_astype(y_raw, 'int64') - 0x1000,
                 ak.values_astype(y_raw, 'int64'))

    return {
        'system': system,
        'silicon': silicon,
        'x': x,
        'y': y
    }

def draw_histogram(data, title, xlabel, ylabel, bins=50, range=[0, 50], log_scale=False):
    import matplotlib.pyplot as plt

    # prepare canvas
    fig, ax = plt.subplots(figsize=(5, 5))

    ax.hist(data, bins=bins, range=range)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if log_scale:
        ax.set_yscale('log')
    plt.savefig(f'fig_{title}.png')
    plt.show()

def fit_time_vs_layer(x, y, w, sigma=0.001, clip_sigma=3.0, max_iter=3, verbose=False):
    # Take array from the inputs
    x = np.ma.compressed(x) 
    y = np.ma.compressed(y)
    w = np.ma.compressed(w)

    y_points = np.unique(y)
    x_points = np.array([
        np.average(x[y == yi], weights=w[y == yi]) for yi in y_points
    ])
    w_points = np.array([np.sum(w[y == yi]) for yi in y_points])
    
    # Verbose option for debug
    if verbose: 
        print(f'x: {x_points}')
        print(f'y: {y_points}')
        print(f'w: {w_points}')

    # Take median of x to exclude irregular values
    x_mean = np.median(x_points)
    # Apply mask with given clip_sigma
    mask = np.abs(x_points - x_mean) <= clip_sigma
    x_points = x_points[mask]
    y_points = y_points[mask]
    w_points = w_points[mask]
    if verbose:
        print(f'xmean: {x_mean}')    
        print(f'x: {x_points}')
        print(f'y: {y_points}')
        print(f'w: {w_points}')

    xerr = np.full_like(x_points, sigma)
    #yerr = np.full_like(y_points, 0.0)

    w_fit = w_points / (xerr ** 2)

    for _ in range(max_iter):
        S   = np.sum(w_fit)
        Sy  = np.sum(w_fit * y_points)
        Syy = np.sum(w_fit * y_points * y_points)
        St  = np.sum(w_fit * x_points)
        Syt = np.sum(w_fit * y_points * x_points)
        Delta = S * Syy - Sy * Sy
        if Delta == 0:
            raise RuntimeError("Singular matrix in weighted fit (insufficient/degenerate data).")

        m = (S * Syt - Sy * St) / Delta
        c = (Syy * St - Sy * Syt) / Delta

        # residuals and reduced chi2-like
        resid = x_points - (m * y_points + c)
        # compute weighted RMS of residuals (use w to normalize)
        chi2 = np.sum(w_points * resid**2)
        # normalized residuals
        norm_resid = resid * np.sqrt(w_points)  # resid / sigma

        # sigma-clipping: remove points with |norm_resid| > clip_sigma
        keep = np.abs(norm_resid) <= clip_sigma
        # if nothing removed, break
        if np.all(keep):
            break
        # else update arrays
        y_points = y_points[keep]
        x_points = x_points[keep]
        w_points = w_points[keep]

     # final covariance
    Var_m = S / Delta
    Var_c = Syy / Delta
    Cov_mc = - Sy / Delta

    return m, c, Var_m, Var_c, Cov_mc

def fit_in_each_layer(x, y, w, l, layer_index, xlabel='', ylabel='', title='', verbose=False):
    # Remove None entry from ak array

    x = ak.drop_none(x)
    y = ak.drop_none(y)
    w = ak.drop_none(w)
    l = ak.drop_none(l)
    if verbose:
        print(f'x: {x}')
        print(f'y: {y}')
        print(f'w: {w}')
        print(f'w: {l}')
        print(ak.type(x))
        print(ak.type(y))
        print(ak.type(w))
        print(ak.type(l))

    # slice array for each layer
    print(f'number of layers {len(layer_index)}')

    means_x = []
    means_y = []
    for ilayer in layer_index:
        # Define mask
        mask = l == ilayer

        # Apply filter and flatten nested array
        data_x = ak.flatten(x[mask])
        data_y = ak.flatten(y[mask])
        data_w = ak.flatten(w[mask])
        #data_l = ak.flatten(l[mask])


        #data = ak.to_numpy(arr)
        median_x = np.median(data_x)

        mad_x = np.median(np.abs(data_x - median_x))  # median absolute deviation
        
        # Apply mask to exclude irregular entries
        mask = np.abs(0.6745 * (data_x - median_x) / mad_x) < 3
        data_x = data_x[mask]
        data_y = data_y[mask]
        data_w = data_w[mask]
        
        # Calcurate weighted mean for x and y
        mean_x = np.sum(data_w * data_x) / np.sum(data_w)
        mean_y = np.sum(data_w * data_y) / np.sum(data_w)

#        mean_x = np.mean(data_x)
#        mean_y = np.mean(data_y)
        if verbose:
            print(mean_x, mean_y)

        means_x.append(mean_x)
        means_y.append(mean_y)

    slope, intercept = np.polyfit(means_x, means_y, 1)#, w=w_points)
    print(slope, intercept)

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))

    ax.scatter(means_x, means_y, alpha=0.5, color='blue')
    ax.set_xlim([110., 130.])
    #ax.set_ylim([0, 65])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    x_fit = np.linspace(min(means_x), max(means_x), 100)
    y_fit = intercept + slope * x_fit 
    ax.plot(x_fit, y_fit, 'r-', linewidth=2, label='fit')

    return slope, intercept, (means_y[0]-intercept)/slope


# ---------- Individual drawing functions ----------
def draw_hist(ax, x, cfg, var, title, stat=None, color='blue', xrange=None, density=False, w=None):
    ax.hist(
        x,
        bins=cfg['bins'],
        range=cfg['range'],
        weights=w,
        histtype=cfg.get('histtype', 'step'),
        color=color,
        label=cfg.get('label', var),
        density=density
    )
    ax.set_xlabel(cfg.get('xlabel', var), loc='right')
    ax.set_ylabel(cfg.get('ylabel', 'Entries/bin'))
    ax.set_title(title)
    if cfg.get('yscale', None) == 'log':
        ax.set_yscale('log')
    if xrange is not None:
        ax.set_xlim(xrange)

    
    if stat is not None:
        from scipy.stats import trim_mean
        mean = trim_mean(x[~np.isnan(x)], 0.1) 
        #mean = np.nanmean(x)
        std = np.nanstd(x)
        # Avoid None or empty arrays
        if mean is None or std is None:
            return
        text = f'Mean = {mean:.3f}\nStd = {std:.3f}'
        # Position text box
        bbox_props = dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray')
        ax.text(
            0.98,
            0.98,
            text,
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=10,
            bbox=bbox_props
        )


def draw_tot_hist(ax, x, cfg, var, title):
    ax.hist(
        x,
        bins=cfg['bins'],
        range=cfg['range_sum'],
        histtype=cfg.get('histtype', 'step'),
        color=cfg.get('color', 'blue'),
        label=f'sum({var})'
    )
    ax.set_xlabel(f"sum of {cfg.get('xlabel', var)}", loc='right')
    ax.set_ylabel(cfg.get('ylabel', 'Entries/bin'))
    ax.set_title(title)

def draw_hist2d(ax, x, y, w, cfg_x, cfg_y, vars, title, fitoption=False, smearing=None):
    if smearing is not None and smearing > 0.0:
        # Separate data and mask
        #data = x.data
        #mask = x.mask

        # Adding Gaussian noise only to valid (non-masked) entries
        #noise = np.zeros_like(data, dtype=float)
        #valid = ~mask
        #noise[valid] = np.random.normal(0, smearing, size=np.count_nonzero(valid))

        # Apply Smearing to data
        #smeared_data = data + noise

        # Mask
        #x = np.ma.MaskedArray(smeared_data, mask=mask, copy=False)
        #= x.to_numpy() + np.random.normal(0, smearing, size=ak.num(x, axis=None))
        x = apply_smearing(x, smearing=smearing)

    h, xedges, yedges, img = ax.hist2d(
        x, y,
        bins=[cfg_x['bins'], cfg_y['bins']],
        range=[cfg_x['range'], cfg_y['range']],
        cmap=plt.get_cmap('viridis').copy(),
        vmin=1e-5
    )
    img.cmap.set_under('white')
    plt.colorbar(img, ax=ax)
    ax.set_xlabel(cfg_x.get('xlabel', vars[0]), loc='right')
    ax.set_ylabel(cfg_y.get('xlabel', vars[1]))
    ax.set_title(title)

    if fitoption:
        m, c, Var_m, Var_c, Cov_mc = fit_time_vs_layer(x,y,w, sigma=0.03, clip_sigma=3.0, max_iter=3, verbose=False)
        print(f'm: {m}')
        print(f'c: {c}')
        '''
        from scipy.stats import linregress
        x_points = np.ma.compressed(x)
        y_points = np.ma.compressed(y)
        w_points = np.ma.compressed(w)
        print(f'x: {x_points}')
        print(f'y: {y_points}')
        print(f'w: {w_points}')

        x_mean = np.median(x_points)
        print(f'xmean: {x_mean}')
        mask = np.abs(x_points - x_mean) <= 3.0
        x_points = x_points[mask]
        y_points = y_points[mask]
        w_points = w_points[mask]

        print(f'x: {x_points}')
        print(f'y: {y_points}')
        print(f'w: {w_points}')


        #slope, intercept, _, _, _ = linregress(x_points, y_points)
        #slope, intercept = np.polyfit(x_points, y_points, 1, w=w_points)
        from scipy.optimize import curve_fit

        def line_func(x, a, b):
            return a * x + b

        # ----------------------
        # Weighted average of x for each y
        # ----------------------
        unique_y = np.unique(y_points)
        x_weighted_mean = np.array([
            np.average(x_points[y_points == yi], weights=w_points[y_points == yi]) for yi in unique_y
        ])

        # ----------------------
        # Linear fit using weighted points
        # ----------------------
        # weight per averaged point = total weight of that y-group
        w_group = np.array([np.sum(w_points[y_points == yi]) for yi in unique_y])
        #slope, intercept = np.polyfit(x_weighted_mean, unique_y, 1, w=w_group)

        ax.scatter(x_weighted_mean, unique_y, s=50, color='blue', alpha=0.5, edgecolors='k')


        p0 = [10.0, -1200.0]
        #print(f'x: {x_points}')
        print(f'x: {x_weighted_mean}')
        print(f'y: {unique_y}')
        print(f'w: {w_group}')
        #print(f'y: {y_points}')
        #print(f'w: {w_points}')

        popt, pcov = curve_fit(line_func, x_weighted_mean, unique_y, p0=p0, sigma=1.0/w_group)
        slope, intercept = popt
        print(slope, intercept)
        x_fit = np.linspace(min(x_points), max(x_points), 100)
        y_fit = intercept + slope * x_fit 
        ax.plot(x_fit, y_fit, 'r-', linewidth=2, label='fit')
        '''


def draw_scatter(ax, x, y, cfg_x, cfg_y, vars, title):
    ax.scatter(x, y, alpha=0.5, color=cfg_x.get('color', 'blue'))
    ax.set_xlim(cfg_x.get('range', None))
    ax.set_ylim(cfg_y.get('range', None))
    ax.set_xlabel(cfg_x.get('xlabel', vars[0]))
    ax.set_ylabel(cfg_y.get('xlabel', vars[1]))
    ax.set_title(title)

# ---------- Main orchestrator ----------
def draw_sanity_check(data, plot_config, to_draw, particle, energy):
    nplots = len(to_draw)
    ncols = min(nplots, 7)
    nrows = int(np.ceil(nplots / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5 * nrows))
    axes = np.ravel(axes)

    for i, draw_item in enumerate(to_draw):
        ax = axes[i]
        vars = draw_item['var']
        plot_type = draw_item.get('type', 'hist')
        title = draw_item.get('title', '')

        if plot_type == 'hist':
            cfg = plot_config[vars[0]]
            x = ak.flatten(data[vars[0]]).to_numpy()
            draw_hist(ax, x, cfg, vars[0], title)

        elif plot_type == 'tot_hist':
            cfg = plot_config[vars[0]]
            x = ak.sum(data[vars[0]], axis=1).to_numpy()
            draw_tot_hist(ax, x, cfg, vars[0], title)

        elif plot_type == 'hist2d':
            cfg_x = plot_config[vars[0]]
            cfg_y = plot_config[vars[1]]
            x = ak.flatten(data[vars[0]]).to_numpy()
            y = ak.flatten(data[vars[1]]).to_numpy()
            w = np.ones_like(x)
            draw_hist2d(ax, x, y, w, cfg_x, cfg_y, vars, title)

        elif plot_type == 'scatter':
            cfg_x = plot_config[vars[0]]
            cfg_y = plot_config[vars[1]]
            x = ak.flatten(data[vars[0]]).to_numpy()
            y = ak.flatten(data[vars[1]]).to_numpy()
            draw_scatter(ax, x, y, cfg_x, cfg_y, vars, title)

        else:
            print(f"Warning: unknown plot_type '{plot_type}' for {vars}")

    plt.subplots_adjust(wspace=0.4, hspace=0.4)
    outfile = f"histograms_{particle}_{energy}.png"
    plt.savefig(outfile)
    print(f"Saved {outfile}")
    plt.show()

def apply_smearing(raw_data, smearing=0.0):
    """
    Smear a numpy.ma.MaskedArray data with Gaussian noise,
    skipping masked (missing) elements.
    """
    # Smearing parameters
    data = raw_data.data
    mask = raw_data.mask

    # Generate Gaussian noise only for valid (non-masked) entries
    noise = np.zeros_like(data, dtype=float)
    valid = ~mask
    noise[valid] = np.random.normal(0, smearing, size=np.count_nonzero(valid))

    # Apply Smearing to data
    smeared_data = data + noise

    # Reconstruct MaskedArray
    smeared = np.ma.MaskedArray(smeared_data, mask=mask, copy=False)

    return smeared

def weighted_std(values, weights):
    avg = np.average(values, weights=weights)
    var = np.average((values - avg)**2, weights=weights)
    return avg, np.sqrt(var)