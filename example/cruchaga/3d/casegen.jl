#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-03-04 18:16:46
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

using StaticArrays
using KernelAbstractions
using OrderedCollections

using EtherGeometry
using EtherDevices
using EtherHeaders
using EtherElems
using BabelSPH

const dim = 3

# * ========== particle properties ========== * #
const intheader = EHeader((alive = 1, tag = 1, movable = 1, cellindex = 1, ncount = 1, nindex = 50))
const floatheader = EHeader((x = dim, m = 1, u = dim, du = dim, rho = 1, drho = 1, p = 1, dr = 1, h = 1, wv = 1, wv_rho = 1))
const nint = length(intheader)
const nfloat = length(floatheader)
const Particle = merge(map(index, (intheader, floatheader))...)

# * ========== box-particles ========== * #
const box_xlen = 0.42f0
const box_ylen = 0.228f0
const box_zlen = 0.44f0
const fluid_xlen = 0.114f0
const fluid_ylen = 0.228f0
const fluid_zlen = 0.114f0
const dr0 = fluid_xlen / 20
const wall_width = 2 * dr0
const x0 = SVector(0.0f0, 0.0f0, 0.0f0)

const total_box = Cuboid(x0 .- (wall_width, wall_width, wall_width), x0 .+ (box_xlen + wall_width, box_ylen + wall_width, box_zlen + wall_width))
const fluid_box = Cuboid(x0, x0 .+ (fluid_xlen, fluid_ylen, fluid_zlen))
const space_box = Cuboid(x0, x0 .+ (box_xlen, box_ylen, box_zlen))

const nmax = num(total_box, dr0)

# * ========== particles ========== * #
const h0 = 1.5f0 * dr0
const rho0 = 1000.0f0
const FluidTag = 1
const WallTag = 2

const device = EDevice{Int32, Float32, CPU}()
particles = E2Elems(device, nmax, (nint, nfloat))

discrete!(total_box, dr0, @views dataf(particles)[:, 1:4])
@inline function tagit(x)
    x_ = SVector(x[1], x[2], x[3])
    if inside(fluid_box, x_)
        return FluidTag
    elseif inside(space_box, x_)
        return 0
    else
        return WallTag
    end
end
datai(particles)[:, Particle.tag] .= tagit.(eachrow(dataf(particles)))
const fluid_slice = findall(datai(particles)[:, Particle.tag] .== FluidTag)
const wall_slice = findall(datai(particles)[:, Particle.tag] .== WallTag)
const space_slice = findall(datai(particles)[:, Particle.tag] .== 0)

datai(particles)[:, Particle.alive] .= 1
datai(particles)[space_slice, Particle.alive] .= 0

dataf(particles)[:, Particle.rho] .= rho0
dataf(particles)[:, Particle.m] .*= dataf(particles)[:, Particle.rho]
dataf(particles)[:, Particle.dr] .= dr0
dataf(particles)[:, Particle.h] .= h0

datai(particles)[fluid_slice, Particle.movable] .= 1
const n_particles = length(fluid_slice) + length(wall_slice)

# * ========== case  ========== * #
case = DataIO.Case("results/cruchaga/3d")
mkpath(case)
DataIO.clean!(case)
appendix = DataIO.appendix()
DataIO.save!(case, particles, appendix)
fetch(case)

config_dict = DataIO.configdict()
config_dict["info"]["name"] = "cruchaga_3d"
config_dict["domain"]["gap"] = 2 * dr0
config_dict["domain"]["x1"] = x0 .- (wall_width, wall_width, wall_width)
config_dict["domain"]["x2"] = x0 .+ (box_xlen + wall_width, box_ylen + wall_width, box_zlen + wall_width)
config_dict["particle"][1] = OrderedDict("n" => n_particles, "expand" => "x->x", "int" => capacity(intheader), "float" => capacity(floatheader))
config_dict["parameter"] = OrderedDict("dr0" => dr0, "h0" => h0, "rho0" => rho0, "FluidTag" => FluidTag, "WallTag" => WallTag)
DataIO.save(case, config_dict)
