#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-25 19:22:01
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

@inline function viscosity(
    ::Classic,
    mj::Real,
    rho::Tuple{<:Real, <:Real},
    u::Tuple{<:StaticVector{N}, <:StaticVector{N}},
    r::Real,
    dw::Real;
    mu::Real = 0,
    h::Real = 0,
) where {N}
    T = typeof(r)
    f::T = 2 * T(mu) * mj * r * dw / (rho[1] * rho[2] * (avoidzero(r, T(h))))
    du = (u[1] .- u[2]) .* f
    return du
end

@inline function viscosity(
    ::Artificial,
    mj::Real,
    rho::Tuple{<:Real, <:Real},
    u::Tuple{<:StaticVector{N}, <:StaticVector{N}},
    hij::Real, # (hi + hj) / 2
    x::StaticArray{N},
    r::Real,
    dw::Real;
    alpha::Real = 0.1f0,
    beta::Real = 0.1f0,
    c::Real = 0,
    h::Real = 0,
) where {N}
    T = typeof(r)
    udotx = dot(u[1] .- u[2], x)
    udotx = udotx > 0 ? udotx : T(0)
    rhoij = T(0.5f0) * (rho[1] + rho[2])
    phi = udotx * hij / avoidzero(r, h)
    f::T = (-T(alpha) * T(c) + T(beta) * phi) * phi / rhoij
    f *= -mj / (rho[1] * rho[2] * r) * dw
    du = x .* f
    return du
end
