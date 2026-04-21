using LinearAlgebra
using Printf
get(ENV, "GKSwstype", "") == "" && (ENV["GKSwstype"] = "100")
using Plots
using Plots.PlotMeasures
using LaTeXStrings

const OUTPUT_DIR = @__DIR__
const HALF = 0.5

const X2 = ComplexF64[0 1; 1 0]
const Y2 = ComplexF64[0 -im; im 0]
const Z2 = ComplexF64[1 0; 0 -1]
const XX = kron(X2, X2)
const YY = kron(Y2, Y2)
const ZZ = kron(Z2, Z2)

function configure_plotting!()
    gr(dpi=320)
    default(
        framestyle=:box,
        background_color=:white,
        foreground_color_subplot=:black,
        guidefontsize=18,
        tickfontsize=12,
        legendfontsize=11,
        linewidth=2.6,
    )
end

family_xticks() = (
    [0.0, 0.125, 0.25, 0.375, 0.5],
    [L"0", L"\pi/8", L"\pi/4", L"3\pi/8", L"\pi/2"],
)

function weyl_gate(c1::Real, c2::Real, c3::Real)
    return exp(-0.5im * (pi * c1 * XX + pi * c2 * YY + pi * c3 * ZZ))
end

function realign(U::AbstractMatrix{ComplexF64})
    R = zeros(ComplexF64, 4, 4)
    for iA in 1:2, iB in 1:2, jA in 1:2, jB in 1:2
        R[(iA - 1) * 2 + jA, (iB - 1) * 2 + jB] = U[(iA - 1) * 2 + iB, (jA - 1) * 2 + jB]
    end
    return R
end

function d1p(c1::Real, c2::Real, c3::Real, p::Float64)
    singular_values = sort(svdvals(realign(weyl_gate(c1, c2, c3))); rev=true)
    return sum(singular_values[2:end] .^ p)^(1.0 / p)
end

function canonical_family_curves(t_values::AbstractVector{<:Real}, p::Float64)
    return (
        cnot=[d1p(t, 0.0, 0.0, p) for t in t_values],
        iswap=[d1p(t, t, 0.0, p) for t in t_values],
        heisenberg=[d1p(t, t, t, p) for t in t_values],
    )
end

function pe_floor(p::Float64; n::Int=600)
    s_values = range(0.0, 0.25; length=n)
    return minimum(d1p(0.5 - s, s, 0.0, p) for s in s_values)
end

function add_canonical_gate_markers!(plt, p::Float64)
    scatter!(plt, [0.0], [d1p(0.0, 0.0, 0.0, p)]; color=:white, marker=:circle, ms=6, markerstrokecolor=:black, markerstrokewidth=0.8, label="Identity")
    scatter!(plt, [0.5], [d1p(0.5, 0.0, 0.0, p)]; color=:cyan, marker=:diamond, ms=8, label="CNOT")
    scatter!(plt, [0.25], [d1p(0.25, 0.25, 0.0, p)]; color=:orange, marker=:utriangle, ms=8, label=L"\sqrt{\mathrm{iSWAP}}")
    scatter!(plt, [0.5], [d1p(0.5, 0.5, 0.0, p)]; color=:limegreen, marker=:rect, ms=7, label="iSWAP")
    scatter!(plt, [0.25], [d1p(0.25, 0.25, 0.25, p)]; color=:gold, marker=:hexagon, ms=7, label=L"\sqrt{\mathrm{SWAP}}")
    scatter!(plt, [0.5], [d1p(0.5, 0.5, 0.5, p)]; color=:red, marker=:diamond, ms=7, label="SWAP")
end

function make_family_panel(
    t_values::AbstractVector{<:Real},
    curves,
    p::Float64;
    ylabel_text,
    title_text,
    ylims,
)
    plt = plot(
        t_values,
        curves.cnot;
        color=:royalblue,
        lw=2.6,
        label="CNOT edge (c,0,0)",
        xlabel=L"c",
        ylabel=ylabel_text,
        title=title_text,
        legend=false,
        ylims=ylims,
        xticks=family_xticks(),
        left_margin=11mm,
        bottom_margin=10mm,
        size=(960, 520),
    )

    plot!(plt, t_values, curves.iswap; color=:darkorange, lw=2.6, label="iSWAP edge (c,c,0)")
    plot!(plt, t_values, curves.heisenberg; color=:darkgreen, lw=2.6, label="Heisenberg diagonal (c,c,c)")
    hline!(plt, [pe_floor(p)]; color=:black, lw=1.4, ls=:dash, label="")
    add_canonical_gate_markers!(plt, p)
    return plt
end

function make_legend_panel()
    legend_panel = plot(
        framestyle=:none,
        legend=false,
        grid=false,
        showaxis=false,
        xlims=(0, 1),
        ylims=(0, 1),
        xticks=false,
        yticks=false,
        left_margin=4mm,
        right_margin=4mm,
        top_margin=0mm,
        bottom_margin=0mm,
    )

    annotate!(legend_panel, 0.21, 0.92, text("Gate families", 14, :black))
    annotate!(legend_panel, 0.67, 0.92, text("Canonical gates", 14, :black))

    line_x0, line_x1, line_xt = 0.05, 0.12, 0.16
    gate_x, gate_xt = 0.54, 0.58
    line_ys = [0.74, 0.58, 0.42, 0.26]
    gate_ys = [0.80, 0.66, 0.52, 0.38, 0.24, 0.10]

    plot!(legend_panel, [line_x0, line_x1], [line_ys[1], line_ys[1]]; color=:royalblue, lw=2.6, label="")
    annotate!(legend_panel, line_xt, line_ys[1], text("CNOT edge (c,0,0)", 13, :black, :left))
    plot!(legend_panel, [line_x0, line_x1], [line_ys[2], line_ys[2]]; color=:darkorange, lw=2.6, label="")
    annotate!(legend_panel, line_xt, line_ys[2], text("iSWAP edge (c,c,0)", 13, :black, :left))
    plot!(legend_panel, [line_x0, line_x1], [line_ys[3], line_ys[3]]; color=:darkgreen, lw=2.6, label="")
    annotate!(legend_panel, line_xt, line_ys[3], text("Heisenberg diagonal (c,c,c)", 13, :black, :left))
    plot!(legend_panel, [line_x0, line_x1], [line_ys[4], line_ys[4]]; color=:black, lw=1.4, ls=:dash, label="")
    annotate!(legend_panel, line_xt, line_ys[4], text("PE lower-face minimum", 13, :black, :left))

    scatter!(legend_panel, [gate_x], [gate_ys[1]]; color=:white, marker=:circle, ms=6, markerstrokecolor=:black, markerstrokewidth=0.8, label="")
    annotate!(legend_panel, gate_xt, gate_ys[1], text("Identity", 13, :black, :left))
    scatter!(legend_panel, [gate_x], [gate_ys[2]]; color=:cyan, marker=:diamond, ms=8, label="")
    annotate!(legend_panel, gate_xt, gate_ys[2], text("CNOT", 13, :black, :left))
    scatter!(legend_panel, [gate_x], [gate_ys[3]]; color=:orange, marker=:utriangle, ms=8, label="")
    annotate!(legend_panel, gate_xt, gate_ys[3], text(L"\sqrt{\mathrm{iSWAP}}", 13, :black, :left))
    scatter!(legend_panel, [gate_x], [gate_ys[4]]; color=:limegreen, marker=:rect, ms=7, label="")
    annotate!(legend_panel, gate_xt, gate_ys[4], text("iSWAP", 13, :black, :left))
    scatter!(legend_panel, [gate_x], [gate_ys[5]]; color=:gold, marker=:hexagon, ms=7, label="")
    annotate!(legend_panel, gate_xt, gate_ys[5], text(L"\sqrt{\mathrm{SWAP}}", 13, :black, :left))
    scatter!(legend_panel, [gate_x], [gate_ys[6]]; color=:red, marker=:diamond, ms=7, label="")
    annotate!(legend_panel, gate_xt, gate_ys[6], text("SWAP", 13, :black, :left))

    return legend_panel
end

function make_family_curves_figure()
    t_values = collect(range(0.0, HALF; length=500))
    curves_p1 = canonical_family_curves(t_values, 1.0)
    curves_p2 = canonical_family_curves(t_values, 2.0)
    curves_p20 = canonical_family_curves(t_values, 20.0)

    panel_p1 = make_family_panel(
        t_values,
        curves_p1,
        1.0;
        ylabel_text=L"d_{1,1}",
        title_text="Rank-1 cost with p=1",
        ylims=(0.0, 3.05),
    )

    panel_p2 = make_family_panel(
        t_values,
        curves_p2,
        2.0;
        ylabel_text=L"d_{1,2}",
        title_text="Rank-1 cost with p=2",
        ylims=(0.0, 1.02 * maximum(vcat(curves_p2.cnot, curves_p2.iswap, curves_p2.heisenberg))),
    )

    panel_p20 = make_family_panel(
        t_values,
        curves_p20,
        20.0;
        ylabel_text=L"d_{1,20}",
        title_text="Rank-1 cost with p=20",
        ylims=(0.0, 1.02 * maximum(vcat(curves_p20.cnot, curves_p20.iswap, curves_p20.heisenberg))),
    )

    figure = plot(
        panel_p1,
        panel_p2,
        panel_p20,
        make_legend_panel();
        layout=grid(4, 1, heights=[0.27, 0.27, 0.27, 0.19]),
        size=(1080, 1980),
    )

    output_path = joinpath(OUTPUT_DIR, "d1_family_curves.png")
    savefig(figure, output_path)
    return output_path
end

function main()
    mkpath(OUTPUT_DIR)
    configure_plotting!()
    output_path = make_family_curves_figure()
    @printf("Saved:\n  %s\n", output_path)
end

main()
