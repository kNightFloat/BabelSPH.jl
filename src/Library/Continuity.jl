#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-24 19:33:07
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

@inline function continuity(::Classic, mj::Real, u::Tuple{<:StaticVector{N}, <:StaticVector{N}}, x::StaticVector{N}, r::Real, dw::Real) where {N}
    return mj * dot(u[1] .- u[2], x) * dw / r
end

@inline function continuity(
    ::Symmetric,
    rhoi::Real,
    volj::Real,
    u::Tuple{<:StaticVector{N}, <:StaticVector{N}},
    x::StaticVector{N},
    r::Real,
    dw::Real,
) where {N}
    return rhoi * volj * dot(u[1] .- u[2], x) * dw / r
end

@inline function diffuse(volj::Real, rho::Tuple{<:Real, <:Real}, r::Real, dw::Real; delta::Real = 0.1f0, h::Real = 0.0f0, c::Real = 0.0f0)
    T = typeof(volj)
    drho = 2 * T(delta) * T(h) * T(c) * dw * volj * (rho[1] - rho[2]) / r
    return drho
end

@inline function densityfilter(volj::Real, rhoj::Real, w::Real;)
    wv = w * volj
    wv_rho = wv * rhoj
    return wv, wv_rho
end
