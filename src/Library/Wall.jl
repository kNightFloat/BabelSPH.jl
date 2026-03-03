#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-25 20:22:03
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

# * SPH MODELING OF TSUNAMI WAVES, http://www.worldscientific.com/doi/abs/10.1142/9789812790910_0003, Rogers & Dalrymple - 2008
# * https://github.com/EtherSPH/EtherSPH.jl/blob/main/src/SPH/Library/BoundaryForce.jl
@inline function compulsive(
    u::Tuple{<:StaticVector{N}, <:StaticVector{N}},
    drj::Real,
    nj::StaticVector{N},
    x::StaticVector{N},
    r::Real;
    c::Real = 1,
    h::Real = 0,
) where {N}
    T = typeof(r)
    psi = abs(dot(x, nj))
    xi = sqrt(max(T(0), r*r - psi*psi))
    eta = psi / drj
    coeff = T(eta > 1 || xi > drj)
    p_xi = abs(1 + cos(pi * xi / drj)) * T(0.5)
    v = dot(u[1] .- u[2], nj)
    beta = T(v > 0 ? 0 : 1)
    c = T(c)
    h = T(h)
    r_psi = (T(0.01)*c*c + beta*c*abs(v)) * abs(1 - eta) / (sqrt(eta) * h)
    nj_ = similar(nj)
    nj_ .= nj .* coeff
    return nj_ .* (coeff * p_xi * r_psi)
end
