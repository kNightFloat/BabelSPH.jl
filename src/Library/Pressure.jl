#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-24 19:57:28
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

@inline function prho2(::Classic, rho::Tuple{<:Real, <:Real}, p::Tuple{<:Real, <:Real})
    return p[1] / (rho[1] * rho[1]) + p[2] / (rho[2] * rho[2])
end

@inline function prho2(::Symmetric, rho::Tuple{<:Real, <:Real}, p::Tuple{<:Real, <:Real})
    return (p[1] + p[2]) / (rho[1] * rho[2])
end

@inline function prho2(::DensityWeighted, rho::Tuple{<:Real, <:Real}, p::Tuple{<:Real, <:Real})
    return 2*(p[1]*rho[1] + p[2]*rho[2]) / ((rho[1] + rho[2]) * rho[1] * rho[2])
end

@inline function pressure(
    policy::AbstractPolicy,
    mj::Real,
    rho::Tuple{<:Real, <:Real},
    p::Tuple{<:Real, <:Real},
    x::StaticVector{N},
    r::Real,
    dw::Real;
    coeff::Real = 0,
) where {N}
    T = typeof(rho[1])
    p_rho2 = prho2(policy, rho, p)
    p_rho2 += abs(p_rho2) * T(coeff)
    p_rho2 *= -mj * dw / r
    du = x .* p_rho2
    return du
end

@inline function extrapolate(volj::Real, rhoj::Real, pj::Real, x::StaticVector{N}, w::Real; g = 0, p0::Real = 0) where {N}
    gdotx = sum(x .* g)
    wv = w * volj
    wv_p = wv * (max(pj, p0) + max(rhoj * gdotx, p0))
    return wv, wv_p
end

@inline function extrapressure(wv::Real, wv_p::Real; p0::Real = 0)
    T = typeof(wv)
    return wv > 0 ? wv_p / wv : T(p0)
end
