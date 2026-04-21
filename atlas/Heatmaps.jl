using LinearAlgebra
get(ENV, "GKSwstype", "") == "" && (ENV["GKSwstype"] = "100")
using Plots
using Plots.PlotMeasures
using LaTeXStrings

const OUTPUT_DIR = @__DIR__

# ============================================================================
# 3D Weyl chamber atlas
#
# The atlas is sampled on the extended Weyl chamber
#   0 <= c3 <= c2 <= c1 <= pi - c2.
# We color each sampled point by the rank-1 and rank-2 determinantal costs and
# save the two corresponding 3D volume plots.
# ============================================================================

const X2 = ComplexF64[0 1; 1 0]
const Y2 = ComplexF64[0 -im; im 0]
const Z2 = ComplexF64[1 0; 0 -1]
const XX = kron(X2, X2)
const YY = kron(Y2, Y2)
const ZZ = kron(Z2, Z2)

function get_weyl_gate(c1::Real, c2::Real, c3::Real)
    return exp(-0.5im * (c1 * XX + c2 * YY + c3 * ZZ))
end

function realign(U::AbstractMatrix{ComplexF64})
    R = zeros(ComplexF64, 4, 4)
    for iA in 1:2, iB in 1:2, jA in 1:2, jB in 1:2
        R[(iA - 1) * 2 + jA, (iB - 1) * 2 + jB] = U[(iA - 1) * 2 + iB, (jA - 1) * 2 + jB]
    end
    return R
end

function compute_costs(c1::Real, c2::Real, c3::Real)
    singular_values = sort(svdvals(realign(get_weyl_gate(c1, c2, c3))); rev=true)
    rank1_cost = sum(singular_values[2:end] .^ 2)
    rank2_cost = sum(singular_values[3:end] .^ 2)
    return rank1_cost, rank2_cost
end

function is_inside_extended_weyl_chamber(c1::Real, c2::Real, c3::Real)
    # These coordinates are normalized by pi while we scan the grid.
    return c1 >= c2 >= c3 >= 0.0 && c1 <= 1.0 - c2
end

function sample_atlas(resolution::Float64)
    c1_values = Float64[]
    c2_values = Float64[]
    c3_values = Float64[]
    rank1_costs = Float64[]
    rank2_costs = Float64[]

    for c1 in 0.0:resolution:1.0, c2 in 0.0:resolution:0.5, c3 in 0.0:resolution:0.5
        is_inside_extended_weyl_chamber(c1, c2, c3) || continue

        c1_rad = c1 * pi
        c2_rad = c2 * pi
        c3_rad = c3 * pi
        rank1_cost, rank2_cost = compute_costs(c1_rad, c2_rad, c3_rad)

        push!(c1_values, c1_rad)
        push!(c2_values, c2_rad)
        push!(c3_values, c3_rad)
        push!(rank1_costs, rank1_cost)
        push!(rank2_costs, rank2_cost)
    end

    return (
        c1=c1_values,
        c2=c2_values,
        c3=c3_values,
        rank1=rank1_costs,
        rank2=rank2_costs,
    )
end

function configure_plotting!()
    gr(size=(800, 700), dpi=300)
    default(
        background_color=:white,
        foreground_color_subplot=:black,
        legend=:topleft,
        guidefontsize=18,
        tickfontsize=11,
    )
end

function add_chamber_wireframe!(plt)
    plot3d!(plt, [0.0, 1.0] .* pi, [0.0, 0.0] .* pi, [0.0, 0.0] .* pi; color=:black, linewidth=1, label="")
    plot3d!(plt, [1.0, 0.5] .* pi, [0.0, 0.5] .* pi, [0.0, 0.0] .* pi; color=:black, linewidth=1, label="")
    plot3d!(plt, [0.0, 0.5] .* pi, [0.0, 0.5] .* pi, [0.0, 0.0] .* pi; color=:black, linewidth=1, label="")
    plot3d!(plt, [0.5, 0.5] .* pi, [0.5, 0.5] .* pi, [0.0, 0.5] .* pi; color=:black, linewidth=1, label="")
    plot3d!(plt, [0.0, 0.5] .* pi, [0.0, 0.5] .* pi, [0.0, 0.5] .* pi; color=:black, linewidth=1, label="")
    plot3d!(plt, [1.0, 0.5] .* pi, [0.0, 0.5] .* pi, [0.0, 0.5] .* pi; color=:black, linewidth=1, label="")
end

function add_gate_markers_3d!(plt)
    scatter3d!(plt, [0.0], [0.0], [0.0]; color=:white, marker=(:circle, 8), markerstrokecolor=:black, markerstrokewidth=0.8, label="Identity")
    scatter3d!(plt, [pi / 2], [0.0], [0.0]; color=:deepskyblue3, marker=(:diamond, 8), markerstrokecolor=:black, markerstrokewidth=0.8, label="CNOT")
    scatter3d!(plt, [pi / 2], [pi / 2], [0.0]; color=:crimson, marker=(:rect, 8), markerstrokecolor=:black, markerstrokewidth=0.8, label="iSWAP")
    scatter3d!(plt, [pi / 2], [pi / 2], [pi / 2]; color=:gold, marker=(:hexagon, 8), markerstrokecolor=:black, markerstrokewidth=0.8, label="SWAP")
end

function horizontal_colorbar(zmin::Real, zmax::Real, cmap, label_text)
    values = collect(range(zmin, zmax, length=400))
    return heatmap(
        values,
        [0.0, 1.0],
        repeat(reshape(values, 1, :), 2, 1);
        color=cmap,
        colorbar=false,
        legend=false,
        xlabel=label_text,
        ylabel="",
        yaxis=false,
        framestyle=:box,
        xticks=:auto,
        xguidefontsize=12,
        tickfontsize=9,
        left_margin=22mm,
        right_margin=22mm,
        top_margin=0mm,
        bottom_margin=4mm,
    )
end

function make_volume_plot(c1_values, c2_values, c3_values, marker_values; colormap, colorbar_label)
    x_ticks = ([0.0, pi / 2, pi], [L"0\qquad", L"\pi/2", L"\pi"])
    y_ticks = ([0.0, pi / 4, pi / 2], [L"\qquad 0", L"\pi/4", L"\pi/2"])
    z_ticks = ([0.0, pi / 4, pi / 2], ["", L"\pi/4", L"\pi/2"])

    plot_object = scatter3d(
        c1_values,
        c2_values,
        c3_values;
        marker_z=marker_values,
        marker=(:circle, 1.5, stroke(0)),
        alpha=0.35,
        xlabel=L"c_1",
        ylabel=L"c_2",
        zlabel=L"c_3",
        title="",
        color=colormap,
        colorbar=false,
        camera=(60, 30),
        xlims=(0, pi),
        ylims=(0, pi / 2),
        zlims=(0, pi / 2),
        xticks=x_ticks,
        yticks=y_ticks,
        zticks=z_ticks,
        label="",
        left_margin=8mm,
        right_margin=8mm,
        bottom_margin=4mm,
    )

    add_chamber_wireframe!(plot_object)
    add_gate_markers_3d!(plot_object)
    colorbar = horizontal_colorbar(extrema(marker_values)..., colormap, colorbar_label)

    return plot(plot_object, colorbar; layout=grid(2, 1, heights=[0.91, 0.09]), size=(860, 760))
end

function main()
    configure_plotting!()

    println("==================================================")
    println("3D Weyl Chamber Atlas")
    println("==================================================")
    println()
    println("Volumetrically sampling the extended Weyl chamber atlas...")

    resolution = 0.015
    atlas_data = sample_atlas(resolution)

    println("Sampled $(length(atlas_data.c1)) points in the dense volume.")
    println()
    println("Generating 3D volume heatmaps...")

    println("Plotting rank-1 atlas volume...")
    rank1_figure = make_volume_plot(
        atlas_data.c1,
        atlas_data.c2,
        atlas_data.c3,
        atlas_data.rank1;
        colormap=:viridis,
        colorbar_label=L"\mathrm{Rank\!-\!1\ Cost}",
    )
    savefig(rank1_figure, joinpath(OUTPUT_DIR, "weyl_heatmap_rank1.png"))

    println("Plotting rank-2 atlas volume...")
    rank2_figure = make_volume_plot(
        atlas_data.c1,
        atlas_data.c2,
        atlas_data.c3,
        atlas_data.rank2;
        colormap=:magma,
        colorbar_label=L"\mathrm{Rank\!-\!2\ Cost}",
    )
    savefig(rank2_figure, joinpath(OUTPUT_DIR, "weyl_heatmap_rank2.png"))

    println("Finished saving volume heatmaps to " * OUTPUT_DIR)
end

main()
