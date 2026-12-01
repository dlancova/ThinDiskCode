import numpy as np

kappa_cgstogu = 1.096795e-22

#help:
def mysqrt(x): return np.sqrt(x)

## IMPORTANT Rs IN KERR

# Event Horizon radius in Kerr metric
def horizon(spin):
    return 1 + np.sqrt(1-spin**2)

def horizon_minus(spin):
    return 1 - np.sqrt(1-spin**2)

# Innermost Stable Circular orbit in Kerr metric (Bardeen+72)
# spin >= 0: prograde orbit, spin < 0: retrograde orbit (counter-rotating disk)
def isco(spin):
    Z1 = 1.0 + np.power(1.0 - spin * spin,1./3.) * (np.power(1.0+spin,1./3.) + np.power(1.0 - spin,1./3.))
    Z2 = np.sqrt(3.0 * spin * spin + Z1 * Z1)

    sgn = np.where(np.asarray(spin) < 0, -1.0, 1.0)
    r = 3.0 + Z2 - sgn * np.sqrt( (3.0 - Z1) * (3.0 + Z1 + 2.0 * Z2) )
    return r if np.ndim(r) else float(r)

# retrograde ISCO for a black hole of spin |spin| (same as isco(-abs(spin)))
def isco_minus(spin):
    Z1 = 1.0 + np.power(1.0 - spin * spin,1./3.) * (np.power(1.0+spin,1./3.) + np.power(1.0 - spin,1./3.))
    Z2 = np.sqrt(3.0 * spin * spin + Z1 * Z1)

    return 3.0 + Z2 + np.sqrt( (3-Z1) * (3.0 + Z1 + 2.0 * Z2) )

# Keplerian orbital velocity at r measured by a ZAMO (Bardeen+72), in units of c
def kepnu(r,a):
    delta = r**2 - 2.*r + a**2
    return (a**2 - 2.*a*np.sqrt(r) + r**2)/(np.sqrt(delta)*(a + r*np.sqrt(r)))

# Efficienty of a NT disk 
def eta(spin):
    return (1 - np.sqrt(1-2/(3*isco(spin))))


# important radii in kerr metric

def ergosphere(spin,theta):
    return (1+np.sqrt(1-(spin**2)*(np.cos(theta))**2))

def ergosphere_minus(spin,theta):
    return (1-np.sqrt(1-(spin**2)*(np.cos(theta))**2))

def photon(spin):
    return 2*(1+np.cos(2/3 * np.arccos(-spin)))


def photon_minus(spin):
    return 2*(1+np.cos(2/3 * np.arccos(spin)))

def mb(spin):
    return (2-spin+ 2* np.sqrt((1-spin)))


def mb_minus(spin):
    return (2 + spin+ 2* np.sqrt((1+spin)))


## CONSTANTS AND UNIT CONVERSION

# Sollar mass in grams
Msun = 1.988435e33 
# c in cm/s
c = 2.998e10
# Gravitational constant in cgs
G = 6.674e-8

# no efficiency? (TO DO!)
Ledd_f = lambda m: 1.26e38 * m

M_f = lambda m: m*Msun
Mdot_f = lambda mdot,m: mdot*Ledd_f(m)/(c**2)

# outer edge of the disk, used for some integrations (make it big (inf))
rout = 1000

def MdotEdd(M,spin):
    return  Ledd_f(M)/(eta(spin) * np.square(c))

### NT coefficients ###
# Q with fix from Page&Thorne 76 (exp is + instead of -)
# L from Page&Thorne 76, as a separate function
class calculate_kerr_coefficients():
    def __init__ (self,a,r,rin=0):
        
        self.A = 1.+((2.*((a**2)*(r**-3.)))+((a**2)*(r**-2.)))
        self.B = 1.+(a*(mysqrt((r**-3.))))
        self.C = 1.+((2.*(a*(mysqrt((r**-3.)))))+(-3./r))
        self.D = 1.+(((a**2)*(r**-2.))+(-2./r))
        aux0=(3.*((a**4.)*(r**-4.)))+((-4.*((a**2)*(r**-3.)))+(4.*((a**2)*(r**-2.))))
        self.E = 1.+aux0
        self.F = 1.+((-2.*(a*(mysqrt((r**-3.)))))+((a**2)*(r**-2.)))
        self.G = 1.+((a*(mysqrt((r**-3.))))+(-2./r))
        self.H = 1.+((-4.*(a*(mysqrt((r**-3.)))))+(3.*((a**2)*(r**-2.))))
        
        # roots of x^3 - 3x + 2a = 0
        x1 = 2.*np.cos(np.arccos(a)/3. - np.pi/3.)
        x2 = 2.*np.cos(np.arccos(a)/3. + np.pi/3.)
        x3 = -2.*np.cos(np.arccos(a)/3.)

        if (rin == 0):
            Risco = isco(a)
        else:
            Risco = rin

        x = mysqrt(r)
        x0 = mysqrt(Risco)
        bracket = (x - x0 - 1.5*a*np.log(x/x0)
                   - 3.*(x1-a)**2/(x1*(x1-x2)*(x1-x3)) * np.log((x-x1)/(x0-x1))
                   - 3.*(x2-a)**2/(x2*(x2-x1)*(x2-x3)) * np.log((x-x2)/(x0-x2))
                   - 3.*(x3-a)**2/(x3*(x3-x1)*(x3-x2)) * np.log((x-x3)/(x0-x3)))
        self.Q = self.B/np.sqrt(self.C) / x * bracket


       


# Inner
class inner_region:
    def __init__(self,r,a,m,mdot,alpha,rin=0):
        r, m, mdot, alpha = (np.asarray(x, dtype=float) for x in (r, m, mdot, alpha))
        
        coefs = calculate_kerr_coefficients(a,r,rin)

        foo = 1/coefs.B*np.sqrt(coefs.C)*1/coefs.H*coefs.Q
        self.H = 5.5e4 * m * mdot * foo

        foo = coefs.B * np.sqrt(coefs.C)* 1/coefs.D * coefs.H * 1/coefs.Q
        self.Sigma = 35.3553 * 1/alpha * 1/mdot * np.power(r,3/2) * foo
        
        foo = np.power(coefs.B,2) * 1/coefs.D * np.power(coefs.H,2)*np.power(coefs.Q,-2)
        self.rho = 3.2e-4 * 1/alpha * 1/m * np.power(mdot,-2) * np.power(r,3/2) * foo
        
        foo = 1/coefs.B * np.power(coefs.C,-1/2)*np.sqrt(coefs.D)*1/coefs.H * coefs.Q
        self.vr = -4.3e9 * alpha * np.square(mdot) * np.power(r,-5/2) * foo
        
        foo = np.power(coefs.D,-1/4)*np.power(coefs.H,1/4)
        self.T = 6.35e7 * np.power(alpha,-1/4)*np.power(m,-1/4)*np.power(r,-3/8) * foo

        foo = np.square(coefs.B)*np.sqrt(coefs.C)*np.power(coefs.D,-17/16)*np.power(coefs.H,25/16)*np.power(coefs.Q,-2)
        self.tau = 1.12e-3 * np.power(alpha,-17/16) *np.power(m,-1/16) * np.power(mdot,-2)*np.power(r,93/32) * foo
        #self.F = 7e26*(1/m*mdot)*1/np.power(r,3)*np.power(coefs.B,-1)*np.sqrt(1/coefs.C)*coefs.L

# Middle region

class middle_region():
    def __init__(self,r,a,m,mdot,alpha,rin=0):
        r, m, mdot, alpha = (np.asarray(x, dtype=float) for x in (r, m, mdot, alpha))
        coefs = calculate_kerr_coefficients(a,r,rin)
        
        foo = np.power(coefs.B,-1/5)*np.sqrt(coefs.C)*np.power(coefs.D,-1/10)*np.power(coefs.H,-1/2)*np.power(coefs.Q,1/5)
        self.H = 1.3e3*np.power(alpha,-1/10)*np.power(m,9/10)*np.power(mdot,1/5) * np.power(r,21/20) * foo

        foo = np.power(coefs.B,-3/5)*np.sqrt(coefs.C)*np.power(coefs.D,-4/5)*np.power(coefs.Q,3/5)
        self.Sigma = 6.52e4 * np.power(alpha,-4./5.) * np.power(m,1./5.) * np.power(mdot,3/5) * np.power(r,-3/5) * foo

        foo = np.power(coefs.B,-2/5) * np.power(coefs.D,-7/10) * np.power(coefs.H,1/2) * np.power(coefs.Q,2/5)
        self.rho = 2.51e1 *  np.power(alpha,-7/10) * np.power(m,-7/10) * np.power(mdot,2/5) * np.power(r,-33/20) * foo
        
        foo = np.power(coefs.B,3/5) * np.power(coefs.C,-1/2) * np.power(coefs.D,-1/5) *  np.power(coefs.Q,-3/5)
        self.vr = - 2.24e6 * np.power(alpha,4/5) * np.power(m,-1/5) * np.power(mdot,2/5) * np.power(r,-2/5) * foo
        
        foo = np.power(coefs.B,-2/5) * np.power(coefs.D,-1/5) *  np.power(coefs.Q,2/5)
        self.T = 4.11e8 * np.power(alpha,-1/5) * np.power(m,-1/5) * np.power(mdot,2/5) * np.power(r,-9/10) * foo
        
        foo = np.power(coefs.B,-1/10) * np.power(coefs.C,1/2) * np.power(coefs.D,-4/5) * np.power(coefs.H,1/4) * np.power(coefs.Q,1/10)
        self.tau = 2.16e1 * np.power(alpha,-4/5) * np.power(m,1/5) * np.power(mdot,1/10) *np.power(r,3/20) * foo    

        
        return

# Outer region
class outer_region:
    def __init__(self,r,a,m,mdot,alpha,rin=0):
        r, m, mdot, alpha = (np.asarray(x, dtype=float) for x in (r, m, mdot, alpha))
 
        coefs = calculate_kerr_coefficients(a,r,rin)
        
        foo = np.power(coefs.B,-3/20)*np.sqrt(coefs.C)*np.power(coefs.D,-1/10)*np.power(coefs.H,-19/40)*np.power(coefs.Q,3/20)
        self.H = 6.88e2*np.power(alpha,-1/10)*np.power(m,9/10)*np.power(mdot,3/20) * np.power(r,9/8) * foo

        foo = np.power(coefs.B,-7/10)*np.sqrt(coefs.C)*np.power(coefs.D,-4/5)*np.power(coefs.H,-1/20)*np.power(coefs.Q,7/10)
        self.Sigma = 2.35e5 * np.power(alpha,-4./5.) * np.power(m,1./5.) * np.power(mdot,7./10.) * np.power(r,-3/4) * foo

        foo = np.power(coefs.B,-11/20) * np.power(coefs.D,-7/10) * np.power(coefs.H,17/40) * np.power(coefs.Q,11/20)
        self.rho = 1.72e2 *  np.power(alpha,-7/10) * np.power(m,-7/10) * np.power(mdot,11/20) * np.power(r,-15/8) * foo
        
        foo = np.power(coefs.B,7/10) * np.power(coefs.C,-1/2) * np.power(coefs.D,-1/5) * np.power(coefs.H,1/20) * np.power(coefs.Q,-7/10)
        self.vr = - 6.72e5 * np.power(alpha,4/5) * np.power(m,-1/5) * np.power(mdot,3/10) * np.power(r,-1/4) * foo
        
        foo = np.power(coefs.B,-3/10) * np.power(coefs.D,-1/5) * np.power(coefs.H,1/20) * np.power(coefs.Q,3/10)
        self.T = 1.16e8 * np.power(alpha,-1/5) * np.power(m,-1/5) * np.power(mdot,3/10) * np.power(r,-3/4) * foo
        
        foo = np.power(coefs.B,-1/5) * np.power(coefs.C,1/2) * np.power(coefs.D,-4/5) * np.power(coefs.H,1/5) * np.power(coefs.Q,1/5)
        self.tau = 79. * np.power(alpha,-4/5) * np.power(m,1/5) * np.power(mdot,1/5) * foo    

        return

## Boundaries between the regions
# inner/middle: P_rad = P_gas,  middle/outer: kappa_ff = kappa_es,
# both evaluated with the middle-region solution (adjacent to both boundaries).
# Gas: mu = 0.5 (ionized hydrogen, consistent with the region formulas above);
# free-free opacity: Kramers, kappa_ff = 6.4e22 rho T^-7/2.

def region_ratios(r,a,m,mdot,alpha,rin=0,mu=0.5):
    """P_rad/P_gas and kappa_ff/kappa_es from the middle-region solution at r [GM/c^2]."""
    mid = middle_region(r,a,m,mdot,alpha,rin)
    Prad = a_rad*mid.T**4/3
    Pgas = mid.rho*k_B*mid.T/(mu*m_H)
    kff = 6.4e22*mid.rho*np.power(mid.T,-3.5)
    return Prad/Pgas, kff/kappa_es

class region_boundaries:
    """Radii [GM/c^2] of the boundaries between the inner, middle and outer regions
    for given spin a, mass m [Msun], mdot [Ledd/c^2] and alpha.

    Attributes:
      r_inner  : (r1, r2) edges of the inner (radiation-pressure dominated) region,
                 P_rad > P_gas for r1 < r < r2; r1 lies just outside the ISCO because the
                 zero-torque condition makes the disk gas-pressure dominated there.
                 Empty tuple if the inner region does not exist (low mdot).
      r_mo     : middle/outer boundary (kappa_ff = kappa_es); nan if not in [rin, rmax].
      rin      : inner edge used (ISCO if rin=0).
    """
    def __init__(self,a,m,mdot,alpha,rin=0,rmax=1e7,n=4000,mu=0.5):
        from scipy.optimize import brentq
        self.rin = isco(a) if rin == 0 else rin
        rr = np.logspace(np.log10(self.rin*(1+1e-6)), np.log10(rmax), n)
        def roots(i):
            f = lambda x: np.log(region_ratios(x,a,m,mdot,alpha,rin,mu)[i])
            v = f(rr)
            idx = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]
            return [brentq(f, rr[k], rr[k+1], xtol=1e-10) for k in idx]
        rad = roots(0)
        self.r_inner = tuple(rad[:2]) if len(rad) >= 2 else ()
        ff = roots(1)
        self.r_mo = ff[-1] if ff else np.nan

    def __repr__(self):
        inner = '(%.4g, %.4g)' % self.r_inner if self.r_inner else 'none'
        return 'region_boundaries(inner region: %s, middle/outer: %.4g) [GM/c^2]' % (inner, self.r_mo)


## Flux

def flux(r,m,a,mdot,rin=0):
    coefs = calculate_kerr_coefficients(a,r,rin)
    Mdot = Mdot_f(mdot,m)
    M = M_f(m)
    fr = coefs.Q/(coefs.B*np.sqrt(coefs.C))
    R = r*G*M/np.power(c,2)
    foo = 3*G*M*Mdot/(8*np.pi*np.power(R,3))
    return foo*fr

# Newtonian formula for flux
def flux_SS(r,m,mdot,rinner=6):
    return 3*G*m*mdot/(8*np.pi*r**(3))*(1-np.sqrt(rinner/r))

class schw_metric:
    def __init__(self,r,theta):
        self.gtt = -(1-2/r)
        self.grr = 1/(1-2/r)
        self.gthth = r**2
        self.gff = r**2*np.sin(theta)**2
        self.ell= -(1/r**(3/2))*(self.gff)/(self.gtt)

# photon trapping radius from Kato's book (where radiation advection starts to dominate)
def rtrap(m,h,mdot):
    return 6./2. * h * mdot 

def OmegaK(r,m):
    R = r * G * M_f(m)/np.power(c,2)
    foo = G * M_f(m)/np.power(R,3)
    return np.sqrt(foo)

def rad_cooling(r,sigma,mdot,alpha = 0.1):
    kappa = 1
    foo = 8/(np.sqrt(2*np.pi)*kappa)
    return foo * np.power(r,-9/4) * np.sqrt(mdot/(alpha*sigma))


def adv_cooling(r,Sigma,mdot,alpha = 0.1):
    xi = 1
    foo = xi/(4*np.pi*np.pi) * np.power(r,-7/2)
    return foo * np.power(mdot,2)/(alpha*Sigma)

class orb_freqs:
    def __init__ (self,r,m,a):
        self.fK = np.power(c,3)/(2*np.pi*G*M_f(m)) * (1/(a + np.power(r,3/2)))
        
        # radial epicyclic
        bar = 8*a*(np.power(1/r,3/2)) - 3*a**2*(np.square(1/r))
        foo = np.sqrt (1-6/(r)+bar)
        self.fr = self.fK * foo 

        # vertical epicyclic
        foo = 1-4*a*np.power(1/r,3/2)  + 3*a**2*np.square(1/r) 
        self.fth = self.fK * np.sqrt(foo)

# Keplerian specific angular momentum u_phi in Kerr (r in r_g, result in units of GM/c)
# rin is not used (kept so that existing calls still work)
def ell_Kep_GR(r,a,rin=None):
    C = 1. - 3./r + 2.*a*np.power(r,-1.5)
    F = 1. - 2.*a*np.power(r,-1.5) + a**2/r**2
    return np.sqrt(r)*F/np.sqrt(C)

# Keplerian angular velocity in Kerr, 1/(r^3/2 + a) (in units of c^3/GM)
# rin is not used (kept so that existing calls still work)
def Omega_Kep_GR(r,a,rin=None):
    B = 1. + a*np.power(r,-1.5)
    return np.power(r,-3./2.)/B

## THERMAL EQUILIBRIUM (S-CURVE): Q+ = Q_rad + Q_adv ON THE SIGMA-T PLANE
# Local one-zone vertically-averaged model in the Kerr metric:
#   Omega   = c^3/GM / (r^3/2 + a)                       (GR Keplerian)
#   Omega_z = Omega * (1 - 4a r^-3/2 + 3a^2 r^-2)^1/2    (vertical epicyclic, sets H)
#   P = Prad + Pgas,  Pgas = rho k T/(mu m_H),  rho = Sigma/(2H),  H = 2P/(Omega_z^2 Sigma)
#   kappa = kappa_es + kappa_ff,  kappa_ff = kappa_0 rho T^-7/2 (Kramers)
#   Q+    = 3 alpha P H Omega              (both faces; = 9/4 nu Sigma Omega^2 with nu = 2/3 alpha cs H)
#   Q_rad = 16 sigma T^4 / (3 kappa Sigma) (both faces, tau = kappa Sigma / 2)
#   Q_adv = xi Mdot Pi / (2 pi R^2 Sigma), Pi = 2 H P   (advective cooling, e.g. Abramowicz+88)
#   Mdot from Q+ = 2 F_NT = 3 G M Mdot / (4 pi R^3) * Q/(B sqrt(C))   (Novikov-Thorne flux)
# Radii r are in units of r_g = GM/c^2.

k_B = 1.380649e-16       # Boltzmann constant [erg/K]
m_H = 1.6726219e-24      # hydrogen mass [g]
a_rad = 7.5657e-15       # radiation constant [erg cm^-3 K^-4]
sigma_SB = 5.670374e-5   # Stefan-Boltzmann constant [erg cm^-2 s^-1 K^-4]
kappa_es = 0.34          # electron scattering opacity [cm^2/g]
kappa_0 = 0.64e23        # Kramers free-free opacity coefficient [cgs]

def Omega_GR(r, m, a=0.):
    """Keplerian angular velocity in Kerr [s^-1], r in GM/c^2, m in Msun."""
    return np.power(c,3)/(G*M_f(m)) / (np.power(r,1.5) + a)

def Omega_z_GR(r, m, a=0.):
    """Vertical epicyclic frequency in Kerr [s^-1] (sets the vertical gravity)."""
    return Omega_GR(r, m, a) * np.sqrt(1 - 4*a*np.power(r,-1.5) + 3*a**2/r**2)

def total_pressure(Sigma, T, Omega_z, mu=0.5):
    """Total pressure [dyn/cm^2] from P = Prad + Sigma k T/(2 H mu m_H) with H = 2P/(Omega_z^2 Sigma):
    P^2 - Prad P - k_B Sigma^2 T Omega_z^2/(4 mu m_H) = 0, solved exactly (positive root)."""
    Prad = a_rad * T**4 / 3
    K = k_B * Sigma**2 * T * Omega_z**2 / (4 * mu * m_H)
    return 0.5 * (Prad + np.sqrt(Prad**2 + 4 * K))

def mdot_from_heating(Qp, r, m, a=0., rin=0, edd=True):
    """Accretion rate of a steady Novikov-Thorne disk releasing Q+ [erg cm^-2 s^-1, both faces]
    at r [GM/c^2]: Q+ = 3 G M Mdot/(4 pi R^3) * Q/(B sqrt(C)). rin=0 means the ISCO.
    Returns Mdot in units of Ledd/c^2 (edd=True, same convention as Mdot_f) or in g/s."""
    coefs = calculate_kerr_coefficients(a, r, rin)
    fGR = coefs.Q / (coefs.B * np.sqrt(coefs.C))
    R = r * G * M_f(m) / c**2
    Mdot = 4 * np.pi * R**3 * Qp / (3 * G * M_f(m) * fGR)
    return Mdot * c**2 / Ledd_f(m) if edd else Mdot

class disk_column:
    """One-zone vertical structure and heating/cooling rates [erg cm^-2 s^-1] at surface density
    Sigma [g/cm^2] and central temperature T [K], at radius r [GM/c^2] around a black hole of
    mass m [Msun] and spin a. Attributes: P, Prad, Pgas, H, rho, kappa, Qp, Qrad, Qadv, Mdot [g/s]."""
    def __init__(self, Sigma, T, r, m, alpha=0.1, a=0., mu=0.5, xi=1.5, rin=0):
        Om, Oz = Omega_GR(r, m, a), Omega_z_GR(r, m, a)
        self.P = total_pressure(Sigma, T, Oz, mu)
        self.Prad = a_rad * T**4 / 3
        self.Pgas = self.P - self.Prad
        self.H = 2 * self.P / (Oz**2 * Sigma)
        self.rho = Sigma / (2 * self.H)
        self.kappa = kappa_es + kappa_0 * self.rho * np.power(T, -3.5)
        self.Qp = 3 * alpha * self.P * self.H * Om
        self.Qrad = 16 * sigma_SB * T**4 / (3 * self.kappa * Sigma)
        self.Mdot = mdot_from_heating(self.Qp, r, m, a, rin, edd=False)
        R = r * G * M_f(m) / c**2
        self.Qadv = xi * self.Mdot * 2 * self.H * self.P / (2 * np.pi * R**2 * Sigma)

def heating_cooling(Sigma, T, r, m, alpha=0.1, a=0., mu=0.5, xi=1.5, rin=0):
    """Q+, Q_rad, Q_adv [erg cm^-2 s^-1] (see disk_column). xi=0 switches advection off."""
    d = disk_column(Sigma, T, r, m, alpha, a, mu, xi, rin)
    return d.Qp, d.Qrad, d.Qadv

class scurve:
    """Thermal-equilibrium curve Q+ = Q_rad + Q_adv at fixed radius r [GM/c^2]
    (thin-disk S-curve, plus the slim-disk branch when advection is on).

    Parameters: m [Msun], alpha, a (spin), mu (mean molecular weight), xi (advection
    coefficient; xi=0 or advection=False gives the radiative-only S-curve), rin (0 = ISCO).

    Roots are found by bracketing + Brent's method in two sweeps (Sigma at each T, and T at
    each Sigma, on log grids). Mdot increases monotonically along the curve, so the points
    are ordered by Mdot.

    Attributes: T [K], Sigma [g/cm^2], mdot (Ledd/c^2), Mdot [g/s], H_R (H/R),
    Qp, Qrad, Qadv [erg cm^-2 s^-1].
    """
    def __init__(self, r, m, alpha=0.1, a=0., mu=0.5, xi=1.5, advection=True,
                 T_min=1e5, T_max=1e10, nT=300, Sigma_min=1e-2, Sigma_max=1e8, nSigma=400, rin=0):
        from scipy.optimize import brentq
        xi = xi if advection else 0.
        self.r, self.m, self.alpha, self.a, self.mu, self.xi, self.rin = r, m, alpha, a, mu, xi, rin
        def g(S, T):
            qp, qr, qa = heating_cooling(S, T, r, m, alpha, a, mu, xi, rin)
            return np.log(qp / (qr + qa))
        Ts = np.logspace(np.log10(T_min), np.log10(T_max), nT)
        Sgrid = np.logspace(np.log10(Sigma_min), np.log10(Sigma_max), nSigma)
        Tout, Sout = [], []
        def sweep(xs, ys, fixed_is_T):
            for x in xs:
                vals = g(ys, x) if fixed_is_T else g(x, ys)
                idx = np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
                for i in idx:
                    h = (lambda u: g(np.exp(u), x)) if fixed_is_T else (lambda u: g(x, np.exp(u)))
                    y0 = np.exp(brentq(h, np.log(ys[i]), np.log(ys[i + 1]), xtol=1e-12))
                    Tout.append(x if fixed_is_T else y0)
                    Sout.append(y0 if fixed_is_T else x)
        sweep(Ts, Sgrid, True)
        sweep(Sgrid, Ts, False)
        T_, S_ = np.array(Tout), np.array(Sout)
        d = disk_column(S_, T_, r, m, alpha, a, mu, xi, rin)
        order = np.argsort(d.Mdot)
        self.T, self.Sigma = T_[order], S_[order]
        self.Qp, self.Qrad, self.Qadv = d.Qp[order], d.Qrad[order], d.Qadv[order]
        self.Mdot = d.Mdot[order]
        self.mdot = self.Mdot * c**2 / Ledd_f(m)
        self.H_R = d.H[order] / (r * G * M_f(m) / c**2)

    def plot(self, y='T', ax=None, edd=True, **kwargs):
        """Plot the curve as Sigma-T (y='T') or Sigma-Mdot (y='mdot').
        edd: Mdot in Eddington units (Ledd/c^2) if True, else g/s. Extra kwargs go to ax.plot."""
        import matplotlib.pyplot as plt
        if ax is None:
            ax = plt.gca()
        if y == 'T':
            yy, ylabel = self.T, r'$T\,(\mathrm{K})$'
        elif y == 'mdot':
            yy = self.mdot if edd else self.Mdot
            ylabel = r'$\dot{M}\,(L_\mathrm{Edd}/c^2)$' if edd else r'$\dot{M}\,(\mathrm{g\,s^{-1}})$'
        else:
            raise ValueError("y must be 'T' or 'mdot'")
        line, = ax.plot(self.Sigma, yy, **kwargs)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel(r'$\Sigma\,(\mathrm{g\,cm^{-2}})$')
        ax.set_ylabel(ylabel)
        return line
