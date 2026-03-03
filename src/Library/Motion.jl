#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-25 20:12:17
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

@inline function move!(x::StaticVector{N}, v::StaticVector{N}, a::StaticVector{N}; dt::Real = 0, g = 0) where {N}
    T = eltype(a)
    a .+= g
    x .+= (v .+ a .* (T(0.5f0) * T(dt))) .* T(dt)
    v .+= a .* T(dt)
    a .= zero(T)
end
