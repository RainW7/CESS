"""P1 static source/optics separation with analytic Gaussian pixel integrals.

This independent research module leaves the CESS 1D runtime untouched. Source Gaussian
and monochromatic Gaussian PSF are distinct models. At each wavelength the
static centroid-frozen geometry translates the intrinsic source without shear;
the convolution has summed variances and is integrated over detector pixels
exactly using Gaussian CDF differences. No CIC, extra pixel kernel or spectral
LSF is applied. This analytic marginalization is NOT a rotating-disk model.
"""
from dataclasses import dataclass,asdict
import numpy as np
from scipy.special import ndtr
from .models import photon_packets


def _finite_pair(pair,name,positive=False):
    a=np.asarray(pair,dtype=float)
    if a.shape!=(2,) or np.any(~np.isfinite(a)) or np.any(a<=0 if positive else a<0):
        raise ValueError(name+' must be a finite '+('positive' if positive else 'nonnegative')+' pair')
    return a


@dataclass(frozen=True)
class IntrinsicGaussian:
    sigma_x_pixel: float
    sigma_y_pixel: float
    def __post_init__(self):
        _finite_pair((self.sigma_x_pixel,self.sigma_y_pixel),'intrinsic sigma')
    def provenance(self):
        return asdict(self)|{'model':'axis-aligned intrinsic Gaussian; infinite unit integral',
            'status':'toy source shape, not an inferred catalogue morphology',
            'input_includes_psf':False,'source_plane_sampling':'analytic marginalization'}


@dataclass(frozen=True)
class GaussianOptics:
    sigma_x_ref_pixel: float
    sigma_y_ref_pixel: float
    lambda_ref_A: float=8000.
    wavelength_power: float=0.
    def __post_init__(self):
        _finite_pair((self.sigma_x_ref_pixel,self.sigma_y_ref_pixel),'optical sigma',positive=True)
        if not np.isfinite(self.lambda_ref_A) or self.lambda_ref_A<=0 or not np.isfinite(self.wavelength_power):
            raise ValueError('finite positive wavelength reference and finite power required')
    def sigma(self,wave):
        scale=(np.asarray(wave)/self.lambda_ref_A)**self.wavelength_power
        sx,sy=self.sigma_x_ref_pixel*scale,self.sigma_y_ref_pixel*scale
        if np.any(~np.isfinite(sx)) or np.any(~np.isfinite(sy)) or np.any(sx<=0) or np.any(sy<=0):
            raise ValueError('invalid monochromatic PSF width')
        return sx,sy
    def provenance(self):
        return asdict(self)|{'model':'monochromatic Gaussian PSF applied after dispersion',
            'status':'explicit toy optics; CSST calibration unknown',
            'additional_spectral_lsf':'none; template_lsf unknown is not deconvolved',
            'pixel_response':'single exact rectangular pixel integral'}


def rectangle_probability(lo,hi,center,sigma):
    """Stable Gaussian CDF difference; broadcasting permitted."""
    a=(np.asarray(lo)-center)/sigma;b=(np.asarray(hi)-center)/sigma
    return np.where(a>=0,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a))


def monochromatic_image(shape,origin_xy,center_xy,intrinsic,optics,wavelength_A):
    """Unit-full-source pixel probabilities; detector tails remain lost."""
    sx,sy=optics.sigma(wavelength_A)
    sx=np.sqrt(intrinsic.sigma_x_pixel**2+sx**2)
    sy=np.sqrt(intrinsic.sigma_y_pixel**2+sy**2)
    x=np.arange(shape[1])+origin_xy[0];y=np.arange(shape[0])+origin_xy[1]
    px=rectangle_probability(x-.5,x+.5,center_xy[0],sx)
    py=rectangle_probability(y-.5,y+.5,center_xy[1],sy)
    return py[:,None]*px[None,:]


def render_gaussian(sed,response,intrinsic,optics,geometry,*,source_xy,shape,
                    origin_xy,area_cm2,total_time_s,max_step_A=5.,quadrature_order=4,
                    work_elements=524288):
    """Cumulative electrons with wavelength-dependent optical kernel.

    Geometry is frozen at source center. Rectangular native pixel integration is
    exact for this Gaussian model. Source is analytic/infinite, hence no finite
    source-stamp loss. Detector truncation is retained independently of beam loss.
    """
    if len(shape)!=2 or any(not isinstance(v,(int,np.integer)) or v<=0 for v in shape):
        raise ValueError('positive integer 2D shape required')
    for pair in [source_xy,origin_xy]:
        if np.asarray(pair).shape!=(2,) or np.any(~np.isfinite(pair)):
            raise ValueError('finite detector source/origin coordinate pair required')
    if np.any(np.asarray(origin_xy) != np.floor(np.asarray(origin_xy))):
        raise ValueError('origin_xy must be integer detector pixel centers')
    if any(not np.isfinite(v) or v<=0 for v in [area_cm2,total_time_s]):
        raise ValueError('positive finite collecting area and time required')
    if not isinstance(work_elements,int) or work_elements<1:
        raise ValueError('positive integer work budget required')
    anchor=geometry.provenance.get('source_xy_detector')
    if anchor is not None and not np.array_equal(source_xy,anchor):
        raise ValueError('geometry anchor must equal source center')
    limits=np.asarray(geometry.dx_range,dtype=float)
    wave,ph=photon_packets(sed,response,max_step_A=max_step_A,
        quadrature_order=quadrature_order,
        additional_knots_A=geometry.wavelength(limits[np.isfinite(limits)]))
    electrons=ph*area_cm2*total_time_s
    dx,dy,valid=geometry.offsets(wave)
    geometry_loss=float(electrons[~valid].sum())
    wave=wave[valid];weights=electrons[valid]
    cx=source_xy[0]+dx[valid];cy=source_xy[1]+dy[valid]
    x=np.arange(shape[1])+origin_xy[0];y=np.arange(shape[0])+origin_xy[1]
    image=np.zeros(shape);detector_loss=0.
    block=max(1,work_elements//max(shape))
    for i in range(0,len(wave),block):
        sl=slice(i,i+block)
        sx,sy=optics.sigma(wave[sl])
        sx=np.sqrt(sx*sx+intrinsic.sigma_x_pixel**2)
        sy=np.sqrt(sy*sy+intrinsic.sigma_y_pixel**2)
        px=rectangle_probability(x[None,:]-.5,x[None,:]+.5,cx[sl,None],sx[:,None])
        py=rectangle_probability(y[None,:]-.5,y[None,:]+.5,cy[sl,None],sy[:,None])
        captured=px.sum(axis=1)*py.sum(axis=1)
        detector_loss+=float(np.sum(weights[sl]*(1-captured)))
        image+=(py*weights[sl,None]).T@px
    expected=float(electrons.sum());captured=float(image.sum())
    budget={'input_response_e':expected,'geometry_loss_e':geometry_loss,
        'detector_loss_e':detector_loss,'captured_e':captured,
        'closure_error_e':expected-geometry_loss-detector_loss-captured,
        'source_stamp_loss_e':0.,'packet_count':len(electrons),
        'valid_packet_count':len(wave),'max_step_A':max_step_A,
        'quadrature_order':quadrature_order,'area_cm2':area_cm2,
        'total_time_s':total_time_s,'source_model':intrinsic.provenance(),
        'optical_model':optics.provenance(),
        'geometry':{'lambda0_A':geometry.lambda0_A,'dlambda_dp':geometry.dlambda_dp,
                    'slope':geometry.slope,'intercept':geometry.intercept,
                    'xoff':geometry.xoff,'yoff':geometry.yoff,
                    'dx_range':list(geometry.dx_range),'provenance':geometry.provenance},
        'work_elements':work_elements,
        'spectrum':{'wave_A':sed.wave_A.tolist(),'fnu_ujy':sed.fnu_ujy.tolist(),
                    'provenance':sed.provenance},
        'response':{'wave_A':response.wave_A.tolist(),'efficiency':response.efficiency.tolist(),
                    'provenance':response.provenance},
        'status':'conditional research model; not calibrated CSST',
        'source_xy':list(source_xy),'origin_xy':[int(v) for v in origin_xy],'shape_yx':list(shape),
        'units':'expected electrons over total_time_s; no detector noise',
        'model_origin':'docs/cess_plus_p1_20261025/optical_reference.py'}
    return image,budget
