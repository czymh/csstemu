"""Frozen wide-domain matter power spectra and per-cosmology inference cache."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline

_DATA = Path(__file__).resolve().parents[1]/'data'


@lru_cache(maxsize=6)
def _weights(name):
    with np.load(_DATA/f'wide_{name}.npz', allow_pickle=False) as archive:
        return dict(archive)


@lru_cache(maxsize=4)
def _sigma_normalization(name):
    return json.loads((_DATA/f'wide_{name}.json').read_text())


@lru_cache(maxsize=1)
def _bounds():
    # Domain checks, including CAMB fallback, do not need the linear network.
    with np.load(_DATA/'wide_linear.npz', allow_pickle=False) as archive:
        return archive['cosmology_bounds']


def supports(theta):
    bounds = _bounds()
    return (np.all(np.isfinite(theta)) and np.all(theta >= bounds[:,0])
            and np.all(theta <= bounds[:,1]) and theta[5]+theta[6] <= -.1 + 4*np.finfo(float).eps)


def _forward(x, weights):
    depth = int(weights['depth'])
    for i in range(depth+1):
        x = x @ weights[f'weight_{i}'].T + weights[f'bias_{i}']
        if i < depth:
            alpha, beta = weights[f'alpha_{i}'], weights[f'beta_{i}']
            x = x*(beta+(1-beta)*np.exp(-np.logaddexp(0,-alpha*x)))
    return x @ weights['decoder'] + weights['offset']


class WideMatter:
    """Cache the two linear spectra and shared nonlinear inputs for one cosmology."""

    def __init__(self, theta):
        self.theta = theta
        weights = _weights('linear')
        self.z, self.k = weights['z'], weights['k']
        self.logk = np.log(self.k)
        bounds = weights['cosmology_bounds'].copy()
        scaled = theta.copy()
        scaled[4] = np.log(scaled[4])
        bounds[4] = np.log(bounds[4])
        params = 2*(scaled-bounds[:,0])/np.diff(bounds,axis=1)[:,0]-1
        self.inputs = np.column_stack([np.tile(params,(len(self.z),1)),
                                       2*np.log1p(self.z)/np.log(4.)-1])
        self.spectra = {}
        self.splines = {}
        self.sigma_feature = None

    def _linear(self):
        r"""Cache :math:`\lg P_{\rm N1},\lg P_{\rm N3}` in (Mpc/h)^3."""
        n1 = _forward(self.inputs,_weights('linear')).reshape(len(self.z),2,len(self.k))
        n1 += np.log10(self.theta[4]/2.1)
        n3 = n1
        if self.theta[7] != 0:
            x = self.inputs.copy()
            lo,hi = _weights('linear')['cosmology_bounds'][4]
            x[:,4] = 2*(np.log(2.1)-np.log(lo))/(np.log(hi)-np.log(lo))-1
            n3 = n1 + _forward(x,_weights('conversion')).reshape(n1.shape)
        self.spectra['linear'] = (n1,n3)

    def _nonlinear(self, model):
        r"""Cache :math:`P_{\rm nl}=P_{\rm lin}B` in (Mpc/h)^3."""
        n1,n3 = self.spectra['linear']
        if self.sigma_feature is None:
            fine = np.linspace(self.logk[0],self.logk[-1],4096)
            q = np.exp(fine)
            t = 8*q
            window = 3*(np.sin(t)-t*np.cos(t))/t**3
            weight = q**3*window**2/(2*np.pi**2)
            # Reproduce the log-power convention used by the frozen training feature.
            log_power = CubicSpline(self.logk,n1[:,1]*np.log(10),axis=-1)(fine)
            self.sigma_feature = .5*np.log10(trapezoid(10**log_power*weight,x=fine,axis=-1))
        def factor(name):
            norm = _sigma_normalization(name)
            x = np.column_stack((self.inputs,(self.sigma_feature-norm['mean'])/norm['std']))
            return _forward(x,_weights(name))[:,None,:]

        boost = factor(f'{model}_cb')
        p1 = n1 + boost
        p3 = p1 if self.theta[7] == 0 else n3 + boost + factor(f'{model}_transfer')
        self.spectra[model] = (p1,p3)

    def power(self, model, z, k, cb, split):
        r"""Return :math:`P(k,z)` in (Mpc/h)^3 for comoving k in h/Mpc."""
        if split not in ('single','degenerate'):
            raise ValueError(f'Unsupported neutrino_mass_split {split!r}')
        if 'linear' not in self.spectra:
            self._linear()
        if model not in self.spectra:
            self._nonlinear(model)
        key = (model,int(split=='degenerate'),int(not cb))
        values = self.spectra[model][key[1]][:,key[2]]
        if np.array_equal(z,self.z) and np.array_equal(k,self.k):
            return 10**values
        if key not in self.splines:
            self.splines[key] = CubicSpline(self.logk,values,axis=-1)
        if not np.all(np.isfinite(k) & (k > 0)):
            raise ValueError('Wavenumbers must be finite and positive.')
        logk = np.log(k)
        sampled = self.splines[key](logk)
        # FFTLog extends beyond the trained grid. Continue each end as a power law.
        for edge, neighbor, mask in ((0, 1, k < self.k[0]), (-1, -2, k > self.k[-1])):
            if np.any(mask):
                slope = (values[:, edge]-values[:, neighbor])/(self.logk[edge]-self.logk[neighbor])
                sampled[:, mask] = values[:, edge, None] + slope[:, None]*(logk[mask]-self.logk[edge])
        if not np.array_equal(z,self.z):
            sampled = CubicSpline(self.z,sampled,axis=0)(z)
        return 10**sampled
