#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-25 19:58:51
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

@inline function thermal(
    ::Classic,
    volj::Real,
    rhoi::Real,
    theta::Tuple{<:Real, <:Real},
    r::Real,
    dw::Real;
    h::Real = 0,
    kappa::Real = 0,
    cp::Real = 0,
)
    T = typeof(r)
    return 2 * volj * T(kappa) * r * dw * (theta[1] - theta[2]) / (rhoi * avoidzero(r, h) * T(cp))
end
