#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-03-03 21:37:46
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

case = DataIO.Case(joinpath("results", "poiseuille", "2d_re100_same_periodic"))
config_dict = DataIO.configdict(case)
DataIO.read!(case)

const intheader = EHeader(config_dict["particle"][1]["int"] |> dict2nt)
const floatheader = EHeader(config_dict["particle"][1]["float"] |> dict2nt)
const nint = length(intheader)
const nfloat = length(floatheader)
const Particle = merge(map(index, (intheader, floatheader))...)

const cpu = EDevice{Int32, Float64, CPU}()
particles = E2Elems(cpu, config_dict["particle"][1]["n"], (nint, nfloat))
appendix = DataIO.appendix()
DataIO.load!(case, particles; appendix = appendix, step = 199)

fluid_mask = @views datai(particles)[:, Particle.tag] .== 1;
wall_mask = @views datai(particles)[:, Particle.tag] .== 2;
x = @views dataf(particles)[:, Particle.x]
y = @views dataf(particles)[:, Particle.x + 1]
u = @views dataf(particles)[:, Particle.u]
v = @views dataf(particles)[:, Particle.u + 1]
vel = sqrt.(u .^ 2 .+ v .^ 2)
vel[wall_mask] .= NaN;

with_theme(theme_latexfonts()) do
    t = string(round(appendix["TimeValue"], digits = 3))
    fig = Figure(size = (600, 300), fontsize = 18)
    axes = Axis(
        fig[1, 1],
        aspect = DataAspect(),
        title = L"$\sqrt{u^2 + v^2} = |\vec{u}|$ at Time %$t s",
        xlabel = L"x",
        ylabel = L"y",
        xgridvisible = false,
        ygridvisible = false,
        xtickalign = 1,
        ytickalign = 1,
    )
    s = scatter!(axes, x, y, color = vel, colormap = :roma, markersize = 5, nan_color = :gray)
    Colorbar(fig[1, 2], s, height = 150, width = 10, label = "Velocity", ticklabelsize = 16, labelpadding = 5)
    joinpath("examples", "poiseuille", "images", "2d_re100_same_periodic_cmap.png") |> p -> save(p, fig)
    fig
end
