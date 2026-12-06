"""Periodic Morse/site-energy research model and exact voxel-graph thresholds.

Caller parameters are not independently calibrated BVSE parameters. Discrete
graph exactness does not imply continuum convergence or physical validity.
"""
from itertools import product
from collections import deque
import numpy as np
from scipy.special import erfc


class SiteEnergyEvaluator:
    """Morse anion wells + screened Coulomb/Pauli cation repulsion, eV/Angstrom.

    anions maps symbol -> (R0_A, b_A, D_eV); cations maps symbol ->
    (formal_charge, screening_A, exclusion_A). All nonmobile sites need a map.
    """
    def __init__(self, structure, *, anions, cations, mobile_species='Li', pauli=True,
                 shell_stiffness=None, shell_max_A=.15, periodic_cutoff_A=None,
                 born_mayer=None, unscreened_contacts=None):
        if not structure.is_ordered: raise ValueError('ordered host required')
        self.lattice=structure.lattice
        self.pauli=bool(pauli)
        self.shell_stiffness={} if shell_stiffness is None else dict(shell_stiffness)
        if not np.isfinite(shell_max_A) or not 0<=shell_max_A<=.2 or any(not np.isfinite(k) or k<=0 for k in self.shell_stiffness.values()):
            raise ValueError('finite positive shell stiffness and displacement in [0,.2] required')
        self.shell_max_A=shell_max_A
        self.periodic_cutoff_A=periodic_cutoff_A
        self.born_mayer={} if born_mayer is None else dict(born_mayer)
        self.unscreened_contacts={} if unscreened_contacts is None else dict(unscreened_contacts)
        for triple in self.born_mayer.values():
            if len(triple)!=3 or any(not np.isfinite(v) or v<=0 for v in triple):raise ValueError('positive Born-Mayer parameters required')
        if any(not np.isfinite(v) or v<=0 for v in self.unscreened_contacts.values()):raise ValueError('positive contact radii required')
        if periodic_cutoff_A is not None and (not np.isfinite(periodic_cutoff_A) or not 4<=periodic_cutoff_A<=12):
            raise ValueError('bounded periodic cutoff required')
        self.sites=[s for s in structure if s.specie.symbol!=mobile_species]
        self.parameters=[]
        for site in self.sites:
            symbol=site.specie.symbol
            if symbol in anions:
                kind,params='morse',anions[symbol]
            elif symbol in cations:
                kind,params='repulsion',cations[symbol]
            else: raise ValueError('missing explicit host parameters: '+symbol)
            if len(params)!=3 or not np.isfinite(params).all() or min(params)<=0:
                raise ValueError('positive finite parameter triples required')
            self.parameters.append((kind,tuple(params)))
        if not self.sites:raise ValueError('host is empty')
        groups={};self.site_group_indices=[]
        for site,(kind,params) in zip(self.sites,self.parameters):
            key=(kind,params,site.specie.symbol)
            if key not in groups:groups[key]=len(groups)
            self.site_group_indices.append(groups[key])
        self.parameter_groups=list(groups)
        self.site_group_indices=np.array(self.site_group_indices)
        if periodic_cutoff_A is not None:
            from scipy.spatial import cKDTree
            heights=1/np.linalg.norm(self.lattice.reciprocal_lattice_crystallographic.matrix,axis=1)
            count=np.ceil((periodic_cutoff_A+4.0)/heights).astype(int)+1
            if np.prod(2*count+1)*len(self.sites)>1000000:raise ValueError('periodic image budget exceeded')
            shifts=np.array(list(product(*[range(-v,v+1) for v in count])))
            self.image_positions=(np.array([s.coords for s in self.sites])[None,:,:]
                                  +self.lattice.get_cartesian_coords(shifts)[:,None,:]).reshape(-1,3)
            self.image_site_indices=np.tile(np.arange(len(self.sites)),len(shifts))
            self.image_tree=cKDTree(self.image_positions)
            _ns = len(self.sites)
            _s_morse = np.array([k == 'morse' for k, _ in self.parameters], dtype=bool)
            _s_pa = np.array([float(q[0]) for _, q in self.parameters], dtype=float)
            _s_pb = np.array([float(q[1]) for _, q in self.parameters], dtype=float)
            _s_pc = np.array([float(q[2]) for _, q in self.parameters], dtype=float)
            _s_hbm = np.array([self.sites[i].specie.symbol in self.born_mayer for i in range(_ns)], dtype=bool)
            _s_bma = np.array([float(self.born_mayer[self.sites[i].specie.symbol][0]) if _s_hbm[i] else 0.0 for i in range(_ns)], dtype=float)
            _s_bmc = np.array([float(self.born_mayer[self.sites[i].specie.symbol][1]) if _s_hbm[i] else 0.0 for i in range(_ns)], dtype=float)
            _s_bmr = np.array([float(self.born_mayer[self.sites[i].specie.symbol][2]) if _s_hbm[i] else 1.0 for i in range(_ns)], dtype=float)
            self._fast_image_params = {
                'cover_margin_A': float(np.min(count * heights) - periodic_cutoff_A),
                'inv_lat': np.linalg.inv(np.asarray(self.lattice.matrix, dtype=float)),
                'lat_mat': np.asarray(self.lattice.matrix, dtype=float),
                'site_is_morse': _s_morse, 'site_pa': _s_pa, 'site_pb': _s_pb, 'site_pc': _s_pc,
                'site_has_bm': _s_hbm, 'site_bm_amp': _s_bma, 'site_bm_con': _s_bmc, 'site_bm_rho': _s_bmr,
            }

    def _pair(self,kind,params,d,symbol):
        if kind=='morse':
            r0,b,depth=params;displacement=np.zeros_like(d)
            if symbol in self.shell_stiffness:
                k=self.shell_stiffness[symbol];mask=d<(3.2 if symbol in self.born_mayer else min(r0,3.2))
                lo=np.zeros(mask.sum());hi=(np.full(mask.sum(),self.shell_max_A) if symbol in self.born_mayer else np.minimum(self.shell_max_A,np.maximum(0,r0-d[mask])))
                for _ in range(32):
                    mid=(lo+hi)/2;a=np.exp(np.clip((r0-d[mask]-mid)/b,-100,100))
                    slope=2*depth*(a-a*a)/b+k*mid
                    if symbol in self.born_mayer:
                        amplitude,contact,rho=self.born_mayer[symbol]
                        slope-=amplitude*np.exp(np.clip((contact-d[mask]-mid)/rho,-100,100))/rho
                    lo=np.where(slope<0,mid,lo);hi=np.where(slope>=0,mid,hi)
                displacement[mask]=(lo+hi)/2
            exp=np.exp(np.clip((r0-d-displacement)/b,-100,100))
            e=depth*(exp*exp-2*exp)
            if symbol in self.shell_stiffness:e+=.5*self.shell_stiffness[symbol]*displacement**2
            derivative=2*depth*(exp-exp*exp)/b
        else:
            charge,rho,rmin=params;c=14.3996454784255*charge
            e=c*erfc(d/rho)/d
            derivative=c*(-2*np.exp(-(d/rho)**2)/(np.sqrt(np.pi)*rho*d)-erfc(d/rho)/d**2)
            if self.pauli:
                e+=(rmin/d)**12;derivative-=12*rmin**12/d**13
            if symbol in self.unscreened_contacts:
                contact=self.unscreened_contacts[symbol];u=np.clip(1-d/contact,0,1)
                correction=c*(1-erfc(d/rho))/d
                slope=c*(2*np.exp(-(d/rho)**2)/(np.sqrt(np.pi)*rho*d)-(1-erfc(d/rho))/d**2)
                e+=correction*u**4;derivative+=slope*u**4-correction*4*u**3/contact
        if symbol in self.born_mayer:
            amplitude,contact,rho=self.born_mayer[symbol]
            distance=d+displacement if kind=='morse' else d
            repulsion=amplitude*np.exp(np.clip((contact-distance)/rho,-100,100))
            e+=repulsion;derivative-=repulsion/rho
        return e,derivative

    def __call__(self, positions):
        from pymatgen.util.coord import pbc_shortest_vectors
        x=np.asarray(positions,float)
        if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all():raise ValueError('finite Cartesian Nx3 required')
        if self.periodic_cutoff_A is not None:
            from scipy.spatial import cKDTree
            wrapped=self.lattice.get_cartesian_coords(self.lattice.get_fractional_coords(x)%1)
            pairs=self.image_tree.sparse_distance_matrix(cKDTree(wrapped),self.periodic_cutoff_A,output_type='coo_matrix')
            energy=np.zeros(len(x));force=np.zeros_like(x)
            pair_groups=self.site_group_indices[self.image_site_indices[pairs.row]]
            for j,(kind,params,symbol) in enumerate(self.parameter_groups):
                mask=pair_groups==j
                indices=pairs.col[mask];rows=pairs.row[mask];d=np.maximum(pairs.data[mask],1e-6)
                e,derivative=self._pair(kind,params,d,symbol)
                t=np.clip(d-(self.periodic_cutoff_A-1),0,1)
                switch=1-10*t**3+15*t**4-6*t**5;ds=-30*t*t*(1-t)**2
                derivative=derivative*switch+e*ds;e=e*switch
                np.add.at(energy,indices,e)
                np.add.at(force,indices,derivative[:,None]*(self.image_positions[rows]-wrapped[indices])/d[:,None])
            return energy,force
        vectors=pbc_shortest_vectors(self.lattice,self.lattice.get_fractional_coords(x),[s.frac_coords for s in self.sites])
        r=np.maximum(np.linalg.norm(vectors,axis=2),1e-6)
        energy=np.zeros(len(x)); force=np.zeros_like(x)
        for j,(kind,params) in enumerate(self.parameters):
            d=r[:,j]
            e,derivative=self._pair(kind,params,d,self.sites[j].specie.symbol)
            energy+=e; force+=derivative[:,None]*vectors[:,j]/d[:,None]
        return energy,force

    def grid(self, spacing_A=.28, *, min_dimension=24, max_dimension=40):
        if not np.isfinite(spacing_A) or spacing_A<=0 or not 2<=min_dimension<=max_dimension<=64:
            raise ValueError('invalid bounded grid')
        shape=np.clip(np.ceil(np.array(self.lattice.abc)/spacing_A).astype(int),min_dimension,max_dimension)
        frac=np.stack(np.meshgrid(*[np.arange(n)/n for n in shape],indexing='ij'),axis=-1)
        points=self.lattice.get_cartesian_coords(frac.reshape(-1,3))
        values=np.concatenate([self(points[i:i+2048])[0] for i in range(0,len(points),2048)])
        return values.reshape(tuple(shape))


class SpectatorSiteEnergyEvaluator:
    """One active Li, fixed N-1 Li spectators; no many-body Frenkel energy claim."""
    def __init__(self, structure, active_index, host_evaluator, *, screening_A=1.52, exclusion_A=1.52, periodic_cutoff_A=None, charge_product=1.):
        if (type(active_index) is not int or not 0<=active_index<len(structure)
            or structure[active_index].specie.symbol!='Li'
            or any(not np.isfinite(v) or v<=0 for v in (screening_A,exclusion_A))):
            raise ValueError('active Li index and positive spectator parameters required')
        self.host=host_evaluator;self.lattice=structure.lattice
        self.spectators=[s.frac_coords for i,s in enumerate(structure) if i!=active_index and s.specie.symbol=='Li']
        if not np.isfinite(charge_product) or charge_product<=0:raise ValueError('positive spectator charge product required')
        self.screening_A,self.exclusion_A=screening_A,exclusion_A
        self.charge_product=charge_product
        self.periodic_repulsion=None
        if self.spectators and periodic_cutoff_A is not None:
            from pymatgen.core import Structure
            only_spectators=Structure(self.lattice,['Li']*len(self.spectators),self.spectators)
            self.periodic_repulsion=SiteEnergyEvaluator(only_spectators,anions={},cations={'Li':(charge_product,screening_A,exclusion_A)},
                                                        mobile_species='_NONE',periodic_cutoff_A=periodic_cutoff_A)

    def __call__(self, positions):
        from pymatgen.util.coord import pbc_shortest_vectors
        x=np.asarray(positions,float);energy,force=self.host(x)
        if self.periodic_repulsion is not None:
            repulsion,repulsive_force=self.periodic_repulsion(x)
            return energy+repulsion,force+repulsive_force
        if self.spectators:
            vectors=pbc_shortest_vectors(self.lattice,self.lattice.get_fractional_coords(x),self.spectators)
            r=np.maximum(np.linalg.norm(vectors,axis=2),1e-6);rho=self.screening_A;rm=self.exclusion_A
            energy+=np.sum(14.3996454784255*self.charge_product*erfc(r/rho)/r+(rm/r)**12,axis=1)
            derivative=14.3996454784255*self.charge_product*(-2*np.exp(-(r/rho)**2)/(np.sqrt(np.pi)*rho*r)-erfc(r/rho)/r**2)-12*rm**12/r**13
            force+=np.sum(derivative[:,:,None]*vectors/r[:,:,None],axis=1)
        return energy,force

    grid=SiteEnergyEvaluator.grid


def refine_channel_barrier(field, lattice, evaluator, *, max_steps=600):
    """Sub-voxel analytic-force relaxation of the three graph winding witnesses.

    Global grid minimum is locally minimized independently. A nonconverged
    band remains nonconverged; refinement never guarantees mesh convergence.
    """
    from scipy.optimize import minimize
    from .neb_pathway import ClimbingImageMEPSolver,refine_path_saddle
    graph=percolation_thresholds(field)
    shape=np.array(np.shape(field));minimum_index=np.unravel_index(np.argmin(field),shape)
    start=lattice.get_cartesian_coords(np.array(minimum_index)/shape)
    def objective(x):
        e,f=evaluator([x]);return float(e[0]),-f[0]
    local_min=minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-12,'gtol':1e-7})
    energy_min=float(local_min.fun);bands=[]
    for witness in graph['percolating_cycles']['3D']:
        points=lattice.get_cartesian_coords(witness['fractional_path'])
        translation=points[-1]-points[0]
        index=int(np.argmin(evaluator(points[:-1])[0]))
        rotated=np.vstack((points[index:-1],points[:index+1]+translation))
        minimum=minimize(objective,rotated[0],jac=True,method='L-BFGS-B',options={'maxiter':100,'gtol':1e-7})
        rotated[0]=minimum.x;rotated[-1]=minimum.x+translation
        result=ClimbingImageMEPSolver().solve(rotated[0],rotated[-1],evaluator,images=25,initial_path=rotated,
                                             optimizer='fire',max_step_A=.05,step_size=.01,force_tolerance=.03,max_steps=max_steps)
        refined=refine_path_saddle(result['positions_A'],evaluator)
        result['refined_peak_energy_eV']=refined['peak_energy_eV'];bands.append(result)
    return {'raw_grid_barrier_3d_ev':graph['barriers_eV']['3D'],
            'refined_channel_barrier_3d_ev':max(b['refined_peak_energy_eV'] for b in bands)-energy_min,
            'converged':bool(local_min.success) and all(b['converged'] for b in bands),
            'minimum_energy_eV':energy_min,'bands':bands,'grid_shape':shape.tolist(),
            'qualification':'ABSTAIN'}


def percolation_thresholds(field, *, lattice=None, host_fractional=None, host_radii_A=None, neighborhood=26):
    """26-neighbor periodic union-find with integer image potentials and cycle rank.

    Each rank must occur within ONE connected component. Thresholds reference
    the global minimum; disconnected local cages do not imply a low barrier.
    """
    if neighborhood not in (6, 18, 26): raise ValueError('neighborhood must be 6, 18 or 26')
    values=np.asarray(field,float)
    if values.ndim!=3 or min(values.shape)<2 or values.size>262144 or not np.isfinite(values).all():
        raise ValueError('finite 3D field of at most 64^3 voxels required')
    shape=np.array(values.shape); n=values.size
    geometry=(lattice,host_fractional,host_radii_A)
    if any(v is not None for v in geometry) and not all(v is not None for v in geometry):
        raise ValueError('lattice, host coordinates and explicit ionic radii required together')
    if lattice is not None:
        host_fractional=np.asarray(host_fractional,float);host_radii_A=np.asarray(host_radii_A,float)
        if (host_fractional.ndim!=2 or host_fractional.shape[1]!=3 or not len(host_fractional)
            or host_radii_A.shape!=(len(host_fractional),) or not np.isfinite(host_fractional).all()
            or not np.isfinite(host_radii_A).all() or (host_radii_A<0).any()):
            raise ValueError('finite host coordinates and nonnegative radii required')
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree

    flat = values.ravel()
    minimum = float(flat.min())
    shift_pos = 2.0 - minimum if minimum <= 1.0 else 0.0
    half_steps = [v for v in product((-1, 0, 1), repeat=3) if v != (0, 0, 0) and next(x for x in v if x != 0) > 0 and sum(abs(x) for x in v) <= {6: 1, 18: 2, 26: 3}[neighborhood]]
    s_arr = np.array(half_steps, dtype=np.int32)
    gc = np.stack(np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing='ij'), axis=-1).reshape(-1, 3)
    raw_nb = gc[:, None, :] + s_arr[None, :, :]
    wrap_nb = raw_nb % shape[None, None, :]
    img_nb = (raw_nb // shape[None, None, :]).reshape(-1, 3).astype(np.int8)
    u_all = np.repeat(np.arange(n, dtype=np.int32), len(half_steps))
    v_all = (wrap_nb[:, :, 0] * (shape[1] * shape[2]) + wrap_nb[:, :, 1] * shape[2] + wrap_nb[:, :, 2]).reshape(-1).astype(np.int32)
    w_all = np.maximum(flat[u_all], flat[v_all])

    # C++ Kruskal reduction: zero-winding intra-cell cycles NEVER contribute to homology rank!
    is_bnd = (img_nb[:, 0] != 0) | (img_nb[:, 1] != 0) | (img_nb[:, 2] != 0)
    in_u = u_all[~is_bnd]; in_v = v_all[~is_bnd]; in_w = w_all[~is_bnd] + shift_pos
    mst = minimum_spanning_tree(coo_matrix((in_w, (in_u, in_v)), shape=(n, n))).tocoo()
    mst_u = mst.row.astype(np.int32); mst_v = mst.col.astype(np.int32)
    mst_w = np.maximum(flat[mst_u], flat[mst_v])
    mst_im = np.zeros((len(mst_u), 3), dtype=np.int8)

    cand_u = np.concatenate([mst_u, u_all[is_bnd]])
    cand_v = np.concatenate([mst_v, v_all[is_bnd]])
    cand_w = np.concatenate([mst_w, w_all[is_bnd]])
    cand_im = np.vstack([mst_im, img_nb[is_bnd]])
    ord_e = np.argsort(cand_w, kind='stable')
    u_s = cand_u[ord_e].tolist(); v_s = cand_v[ord_e].tolist(); w_s = cand_w[ord_e].tolist()
    ix_s = cand_im[ord_e, 0].tolist(); iy_s = cand_im[ord_e, 1].tolist(); iz_s = cand_im[ord_e, 2].tolist()

    parent = list(range(n)); size = [1] * n
    ox = [0] * n; oy = [0] * n; oz = [0] * n
    bases: list[list[tuple[tuple[int, int, int], tuple[int, int, tuple[int, int, int]]]]] = [[] for _ in range(n)]
    thresholds = [None] * 3; witnesses = [None] * 3
    forest: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n)]
    f_edges: list[tuple[int, int, int, int, int]] = []

    def add_b(rt: int, vx: int, vy: int, vz: int, ed: tuple[int, int, tuple[int, int, int]]) -> None:
        if not (vx or vy or vz): return
        bl = bases[rt]; ln = len(bl)
        if ln == 3: return
        if ln == 0: bl.append(((vx, vy, vz), ed)); return
        u0 = bl[0][0]
        if ln == 1:
            if (u0[1] * vz != u0[2] * vy) or (u0[2] * vx != u0[0] * vz) or (u0[0] * vy != u0[1] * vx):
                bl.append(((vx, vy, vz), ed))
            return
        u1 = bl[1][0]
        if u0[0] * (u1[1] * vz - u1[2] * vy) - u0[1] * (u1[0] * vz - u1[2] * vx) + u0[2] * (u1[0] * vy - u1[1] * vx) != 0:
            bl.append(((vx, vy, vz), ed))

    for i_e in range(len(u_s)):
        a = u_s[i_e]; b = v_s[i_e]; imx = ix_s[i_e]; imy = iy_s[i_e]; imz = iz_s[i_e]
        ra = a; pax = pay = paz = 0
        while parent[ra] != ra:
            pax += ox[ra]; pay += oy[ra]; paz += oz[ra]; ra = parent[ra]
        if parent[a] != ra:
            parent[a] = ra; ox[a], oy[a], oz[a] = pax, pay, paz
        rb = b; pbx = pby = pbz = 0
        while parent[rb] != rb:
            pbx += ox[rb]; pby += oy[rb]; pbz += oz[rb]; rb = parent[rb]
        if parent[b] != rb:
            parent[b] = rb; ox[b], oy[b], oz[b] = pbx, pby, pbz
        dx = pax + imx - pbx; dy = pay + imy - pby; dz = paz + imz - pbz
        if ra == rb:
            if len(bases[ra]) < 3 and (dx or dy or dz):
                add_b(ra, dx, dy, dz, (a, b, (imx, imy, imz)))
            else:
                continue
        else:
            f_edges.append((a, b, imx, imy, imz))
            if size[ra] < size[rb]:
                ra, rb = rb, ra; dx, dy, dz = -dx, -dy, -dz
            parent[rb] = ra; ox[rb], oy[rb], oz[rb] = dx, dy, dz; size[ra] += size[rb]
            for vt, ed in bases[rb]: add_b(ra, vt[0], vt[1], vt[2], ed)
        for k in range(len(bases[ra])):
            if thresholds[k] is None:
                thresholds[k] = float(w_s[i_e] - minimum)
                witnesses[k] = [(list(vt), (ed[0], ed[1], np.array(ed[2], dtype=int))) for vt, ed in bases[ra][:k + 1]]
        if thresholds[2] is not None: break

    for fa, fb, fx, fy, fz in f_edges:
        im_a = np.array([fx, fy, fz], dtype=int)
        forest[fa].append((fb, im_a)); forest[fb].append((fa, -im_a))
    def reconstruct(edge):
        a,b,closing_image=edge
        # The union edges form a forest, so later merges cannot alter this path.
        previous={a:(None,np.zeros(3,int))};queue=deque([a])
        while queue and b not in previous:
            node=queue.popleft()
            for other,image in forest[node]:
                if other not in previous:
                    previous[other]=(node,image);queue.append(other)
        nodes=[];images=[];node=b
        while node is not None:
            nodes.append(node);prior,image=previous[node];images.append(image);node=prior
        nodes.reverse();images.reverse();unwrapped=[];translation=np.zeros(3,int)
        for node,image in zip(nodes,images):
            translation+=image
            unwrapped.append((np.array(np.unravel_index(node,values.shape))/shape+translation).tolist())
        translation-=closing_image
        unwrapped.append((np.array(np.unravel_index(a,values.shape))/shape+translation).tolist())
        result={'fractional_path':unwrapped,'winding_vector':translation.tolist(),
                'maximum_energy_eV':float(flat[nodes].max()),'bottleneck_radius_A':None}
        if lattice is not None:
            from pymatgen.util.coord import pbc_shortest_vectors
            # Radius is a voxel-sampled clearance on this witness, NOT the
            # maximum-clearance path or a continuous saddle estimate.
            distances=np.linalg.norm(pbc_shortest_vectors(lattice,unwrapped,host_fractional),axis=2)
            result['bottleneck_radius_A']=float(np.min(distances-host_radii_A[None,:]))
        return result
    cycles={str(rank+1)+'D':[reconstruct(edge) for _,edge in basis] for rank,basis in enumerate(witnesses) if basis}
    radius=(min(c['bottleneck_radius_A'] for c in cycles['3D']) if lattice is not None and '3D' in cycles else None)
    return {'schema_version':'rhombus-voxel-minimax-v1','grid_shape':list(values.shape),
            'minimum_energy_eV':minimum,'barriers_eV':dict(zip(('1D','2D','3D'),thresholds)),
            'percolating_cycles':cycles,'bottleneck_radius_A':radius,
            'bottleneck_status':'VOXEL_WITNESS_CLEARANCE' if radius is not None else 'HOST_RADII_NOT_SUPPLIED',
            'graph_neighborhood':neighborhood,'calibration_status':'UNQUALIFIED','qualification':'ABSTAIN'}


def build_softbv_evaluator(structure, *, screening_factor=.75):
    """A3 host Hamiltonian: native Morse wall and screened host-cation Coulomb.

    No additional anion Born-Mayer wall, unscreened contact switch, or fitted
    defect offset is included. This is an unqualified static model, not a
    many-body defect-formation calculation. Earlier constructors stay intact.
    """
    from .bvse_parameters import ANIONS,CATIONS
    if not np.isfinite(screening_factor) or screening_factor<=0:
        raise ValueError('positive finite cation screening required')
    cations=dict(CATIONS,Co=(3,.545))
    return SiteEnergyEvaluator(structure,
        anions={s:(v[1],v[2],v[0]) for s,v in ANIONS.items()},
        cations={s:(q,screening_factor*(.76+r),r) for s,(q,r) in cations.items() if s!='Li'},
        pauli=False,periodic_cutoff_A=8.)


class ValenceSumSiteEnergyEvaluator(SiteEnergyEvaluator):
    """Owner-proposed global valence-sum potential, not a validated BVSE model.

    Its 1/4 scaling is a hypothesis about the existing Morse minima. The
    weighted-depth expression is W*(S-2), W=sum(D_i*s_i), avoiding division
    at S=0. Anion bond valences have a C2 cutoff from 5 to 6 Angstrom.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.periodic_cutoff_A is None or self.periodic_cutoff_A < 6:
            raise ValueError('periodic cutoff of at least 6 A required')
        if not any(kind == 'morse' for kind, _, _ in self.parameter_groups):
            raise ValueError('at least one parameterized anion required')

    def _pair(self, kind, params, d, symbol):
        if kind == 'morse':
            return np.zeros_like(d), np.zeros_like(d)
        return super()._pair(kind, params, d, symbol)

    def __call__(self, positions):
        from scipy.spatial import cKDTree
        x=np.asarray(positions,float)
        energy,force=super().__call__(x)
        wrapped=self.lattice.get_cartesian_coords(self.lattice.get_fractional_coords(x)%1)
        pairs=self.image_tree.sparse_distance_matrix(cKDTree(wrapped),6.,output_type='coo_matrix')
        group=self.site_group_indices[self.image_site_indices[pairs.row]]
        count=len(x);total=np.zeros(count);weighted=np.zeros(count);records=[]
        for j,(kind,params,symbol) in enumerate(self.parameter_groups):
            if kind!='morse':continue
            mask=group==j;ix=pairs.col[mask];rows=pairs.row[mask];d=np.maximum(pairs.data[mask],1e-6)
            r0,b,depth=params;raw=.25*np.exp(np.clip((r0-d)/b,-100,100))
            u=np.clip(d-5.,0,1);switch=1-10*u**3+15*u**4-6*u**5
            dswitch=-30*u*u*(1-u)**2
            valence=raw*switch;derivative=raw*(dswitch-switch/b)
            np.add.at(total,ix,valence);np.add.at(weighted,ix,depth*valence)
            records.append((ix,rows,d,depth,valence,derivative))
        energy+=weighted*(total-2.)
        for ix,rows,d,depth,valence,derivative in records:
            excess=np.maximum(valence-.5,0.)
            np.add.at(energy,ix,depth*excess**2)
            slope=(depth*(total[ix]-2.)+weighted[ix]+2*depth*excess)*derivative
            np.add.at(force,ix,slope[:,None]*(self.image_positions[rows]-wrapped[ix])/d[:,None])
        return energy,force
