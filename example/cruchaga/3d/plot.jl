#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-03-04 21:00:12
  @ license: MIT
  @ language: Julia
  @ declaration: BabelSPH.jl is a framework of SPH running on CPU and GPU.
  @ description: /
 =#

using CairoMakie
using KernelAbstractions

using BabelSPH
using EtherDevices
using EtherElems
using EtherHeaders

case = DataIO.Case(joinpath("results", "cruchaga", "3d"))
config_dict = DataIO.configdict(case)
DataIO.read!(case)

const intheader = EHeader(config_dict["particle"][1]["int"] |> dict2nt)
const floatheader = EHeader(config_dict["particle"][1]["float"] |> dict2nt)
const nint = length(intheader)
const nfloat = length(floatheader)
const Particle = merge(map(index, (intheader, floatheader))...)

host = EDevice{Int32, Float32, CPU}()
particles = E2Elems(host, config_dict["particle"][1]["n"], (nint, nfloat))
appendix = DataIO.appendix();

DataIO.load!(case, particles; step = 35, appendix = appendix)

tag = datai(particles)[:, Particle.tag]
fluid_mask = tag .== 1
wall_mask = tag .== 2
fpos = dataf(particles)[fluid_mask, Particle.x:Particle.x+2]
wpos = dataf(particles)[wall_mask, Particle.x:Particle.x+2]
fvels = dataf(particles)[fluid_mask, Particle.u:Particle.u+2]
fvel = sqrt.(fvels[:, 1].^2 + fvels[:, 2].^2 + fvels[:, 3].^2);

with_theme(theme_latexfonts()) do
    t = appendix["TimeValue"]
    t = round(t, digits = 6) |> string
    fig = Figure(size = (600, 600), fontsize = 12)
    axes = Axis3(
        fig[1, 1],
        aspect = :data,
        title = L"$\sqrt{u^2 + v^2} = |\vec{u}|$ at Time %$t s",
        xlabel = L"x",
        ylabel = L"y",
        zlabel = L"z",
        viewmode = :fit,
        azimuth = -0.65 * pi,
        elevation = 0.1 * pi,
    )
    scatter!(
        axes,
        wpos,
        color = :gray,
        markersize = 6,
        marker = :rect,
        alpha = 0.05,
        strokecolor = :white,
        strokewidth = 0.1,
        colorrange = [0.0, 1.6],
    )
    s = scatter!(
        axes,
        fpos,
        color = fvel,
        colormap = :roma,
        markersize = 5,
        marker = :circle,
        alpha = 0.8,
        colorrange = [0.0, 1.6],
    )
    Colorbar(fig[1, 2], s, height = 300, width = 10, label = "Velocity", ticklabelsize = 16, labelpadding = 5)
    joinpath(@__DIR__, "..", "images", "cruchaga_3d.png") |> p -> save(p, fig)
    fig
end
