using LinearAlgebra
using Random
using Statistics
using Printf
get(ENV, "GKSwstype", "") == "" && (ENV["GKSwstype"] = "100")
using Plots
using Plots.PlotMeasures
using LaTeXStrings

# ============================================================================
# Example 76: Exact CNOT complexity in determinantal coordinates
#
# Reduced Weyl chamber:
#   0 <= c3 <= c2 <= c1 <= pi/2
#
# Plotting coordinates:
#   x = d1(U)^2
#   y = d2(U)^2
#
# Exact synthesis fact illustrated here:
#   Gates implementable with at most two CNOTs are exactly the face c3 = 0.
# The one-CNOT family is the edge c2 = c3 = 0 inside that face.
# ============================================================================

const HALF_PI = 0.5 * pi
const CHAMBER_RANDOM_SAMPLES = 130_000
const FACE_RANDOM_SAMPLES = 70_000
const EDGE_RANDOM_SAMPLES = 2_500
const BOUNDARY_RANDOM_SAMPLES = 4_000
const CURVE_POINTS = 801
const WEYL_TOL = 1.0e-12
const VERIFY_TOL = 1.0e-10
const X_LIMITS = (-0.10, 3.10)
const Y_LIMITS = (-0.08, 2.08)

struct WeylDatum
    c1::Float64
    c2::Float64
    c3::Float64
    d2sq::Float64
    d1sq::Float64
end

# Determinantal coordinates for a Weyl point (c1, c2, c3).
d2_squared(c2::Float64, c3::Float64) = 2.0 * (1.0 - cos(c2) * cos(c3))

function d1_squared(c1::Float64, c2::Float64, c3::Float64)
    cos_c1 = cos(c1)
    cos_c2 = cos(c2)
    cos_c3 = cos(c3)
    return 3.0 - cos_c1 * cos_c2 - cos_c1 * cos_c3 - cos_c2 * cos_c3
end

make_datum(c1::Float64, c2::Float64, c3::Float64) = WeylDatum(
    c1,
    c2,
    c3,
    d2_squared(c2, c3),
    d1_squared(c1, c2, c3),
)

lower_curve(d2sq::Float64) = 2.0 * d2sq - 0.25 * d2sq^2
upper_curve(d2sq::Float64) = 2.0 + 0.5 * d2sq

x_values(points::AbstractVector{WeylDatum}) = [point.d1sq for point in points]
y_values(points::AbstractVector{WeylDatum}) = [point.d2sq for point in points]

function random_weyl_coordinates(rng::AbstractRNG)
    coordinates = sort(rand(rng, 3) .* HALF_PI; rev=true)
    return coordinates[1], coordinates[2], coordinates[3]
end

function random_face_coordinates(rng::AbstractRNG)
    coordinates = sort(rand(rng, 2) .* HALF_PI; rev=true)
    return coordinates[1], coordinates[2], 0.0
end

function sample_points(num_samples::Int, rng::AbstractRNG, coordinate_sampler)
    points = WeylDatum[]
    sizehint!(points, num_samples)

    for _ in 1:num_samples
        c1, c2, c3 = coordinate_sampler(rng)
        push!(points, make_datum(c1, c2, c3))
    end

    return points
end

sample_random_reduced_weyl_chamber(num_samples::Int, rng::AbstractRNG) =
    sample_points(num_samples, rng, random_weyl_coordinates)

sample_random_two_cnot_face(num_samples::Int, rng::AbstractRNG) =
    sample_points(num_samples, rng, random_face_coordinates)

sample_random_one_cnot_edge(num_samples::Int, rng::AbstractRNG) =
    sample_points(num_samples, rng, local_rng -> (rand(local_rng) * HALF_PI, 0.0, 0.0))

sample_random_lower_boundary_family(num_samples::Int, rng::AbstractRNG) =
    sample_points(num_samples, rng, local_rng -> begin
        theta = rand(local_rng) * HALF_PI
        (theta, theta, 0.0)
    end)

sample_random_upper_boundary_family(num_samples::Int, rng::AbstractRNG) =
    sample_points(num_samples, rng, local_rng -> begin
        theta = rand(local_rng) * HALF_PI
        (HALF_PI, theta, 0.0)
    end)

function is_inside_two_cnot_strip(point::WeylDatum; tol::Float64=VERIFY_TOL)
    return point.d2sq >= -tol &&
           point.d2sq <= 2.0 + tol &&
           point.d1sq >= lower_curve(point.d2sq) - tol &&
           point.d1sq <= upper_curve(point.d2sq) + tol
end

function gap_summary(points::Vector{WeylDatum}, gaps::Vector{Float64})
    minimum_gap, argmin_index = findmin(gaps)
    return minimum_gap, points[argmin_index]
end

function configure_plotting!()
    gr(dpi=300)
    default(
        size=(980, 720),
        framestyle=:box,
        legend=:outertopright,
        linewidth=2.6,
        gridalpha=0.16,
        guidefontsize=13,
        tickfontsize=10,
        legendfontsize=10,
        markerstrokewidth=0.0,
        background_color=:white,
        foreground_color_subplot=:black,
        left_margin=14mm,
        bottom_margin=10mm,
        right_margin=6mm,
        top_margin=4mm,
    )
end

function add_gate_marker!(
    figure,
    point::WeylDatum;
    label::String,
    color,
    marker,
    markersize::Real,
    strokecolor,
    strokewidth::Real,
)
    scatter!(
        figure,
        [point.d1sq],
        [point.d2sq];
        color=color,
        marker=marker,
        markersize=markersize,
        markerstrokecolor=strokecolor,
        markerstrokewidth=strokewidth,
        label=label,
    )
end

function make_main_figure(
    chamber_points::Vector{WeylDatum},
    two_cnot_points::Vector{WeylDatum},
    one_cnot_points::Vector{WeylDatum},
    identity_gate::WeylDatum,
    cnot_gate::WeylDatum,
    iswap_gate::WeylDatum,
    swap_gate::WeylDatum,
)
    curve_d2 = collect(range(0.0, 2.0, length=CURVE_POINTS))

    figure = scatter(
        x_values(chamber_points),
        y_values(chamber_points);
        color=RGB(0.10, 0.29, 0.43),
        alpha=0.08,
        markersize=1.8,
        label="Full chamber",
        xlabel=L"d_1^2",
        ylabel=L"d_2^2",
        xlims=X_LIMITS,
        ylims=Y_LIMITS,
    )

    scatter!(
        figure,
        x_values(two_cnot_points),
        y_values(two_cnot_points);
        color=RGB(0.87, 0.39, 0.17),
        alpha=0.26,
        markersize=2.4,
        label="Two-CNOT face",
    )

    scatter!(
        figure,
        x_values(one_cnot_points),
        y_values(one_cnot_points);
        color=:black,
        alpha=0.95,
        markersize=3.4,
        label="One-CNOT edge",
    )

    plot!(figure, lower_curve.(curve_d2), curve_d2; color=:darkgreen, lw=3.0, label="")
    plot!(figure, upper_curve.(curve_d2), curve_d2; color=:firebrick, lw=3.0, label="")

    add_gate_marker!(
        figure,
        identity_gate;
        label="Identity",
        color=:white,
        marker=:circle,
        markersize=9,
        strokecolor=:black,
        strokewidth=1.2,
    )
    add_gate_marker!(
        figure,
        cnot_gate;
        label="CNOT",
        color=RGB(0.10, 0.29, 0.85),
        marker=:diamond,
        markersize=10,
        strokecolor=:white,
        strokewidth=0.9,
    )
    add_gate_marker!(
        figure,
        swap_gate;
        label="SWAP",
        color=:gold,
        marker=:hexagon,
        markersize=12,
        strokecolor=:black,
        strokewidth=1.2,
    )
    add_gate_marker!(
        figure,
        iswap_gate;
        label="iSWAP",
        color=:red,
        marker=:rect,
        markersize=7,
        strokecolor=:white,
        strokewidth=0.9,
    )

    return figure
end

function print_point(label::String, point::WeylDatum)
    @printf(
        "  %s: (c1, c2, c3) = (%.8f, %.8f, %.8f), (d1^2, d2^2) = (%.8f, %.8f)\n",
        label,
        point.c1,
        point.c2,
        point.c3,
        point.d1sq,
        point.d2sq,
    )
end

function main()
    rng = MersenneTwister(20260310)
    configure_plotting!()

    println("============================================================")
    println("Exact CNOT complexity in determinantal coordinates")
    println("Reduced Weyl chamber: 0 <= c3 <= c2 <= c1 <= pi/2")
    println("Exact two-CNOT family: c3 = 0")
    println("============================================================")

    chamber_points = sample_random_reduced_weyl_chamber(CHAMBER_RANDOM_SAMPLES, rng)
    face_points = sample_random_two_cnot_face(FACE_RANDOM_SAMPLES, rng)
    one_cnot_points = sample_random_one_cnot_edge(EDGE_RANDOM_SAMPLES, rng)
    lower_family = sample_random_lower_boundary_family(BOUNDARY_RANDOM_SAMPLES, rng)
    upper_family = sample_random_upper_boundary_family(BOUNDARY_RANDOM_SAMPLES, rng)

    identity_gate = make_datum(0.0, 0.0, 0.0)
    cnot_gate = make_datum(HALF_PI, 0.0, 0.0)
    iswap_gate = make_datum(HALF_PI, HALF_PI, 0.0)
    swap_gate = make_datum(HALF_PI, HALF_PI, HALF_PI)

    dense_face_points = vcat(face_points, lower_family, upper_family, one_cnot_points, [identity_gate, cnot_gate])
    chamber_two_cnot_points = vcat(face_points, lower_family, upper_family, one_cnot_points)
    chamber_one_cnot_points = vcat(one_cnot_points, [identity_gate, cnot_gate])
    generic_three_cnot_points = [point for point in chamber_points if point.c3 > WEYL_TOL]

    dense_face_lower_gaps = [point.d1sq - lower_curve(point.d2sq) for point in dense_face_points]
    dense_face_upper_gaps = [upper_curve(point.d2sq) - point.d1sq for point in dense_face_points]
    min_lower_gap, lower_argmin = gap_summary(dense_face_points, dense_face_lower_gaps)
    min_upper_gap, upper_argmin = gap_summary(dense_face_points, dense_face_upper_gaps)

    lower_family_residual = norm(x_values(lower_family) .- lower_curve.(y_values(lower_family)), Inf)
    upper_family_residual = norm(x_values(upper_family) .- upper_curve.(y_values(upper_family)), Inf)

    generic_face_violations = count(point -> point.c3 <= WEYL_TOL, generic_three_cnot_points)
    generic_projected_overlap = [point for point in generic_three_cnot_points if is_inside_two_cnot_strip(point)]

    @printf("Random reduced-chamber samples         : %d\n", length(chamber_points))
    @printf("Random c3 = 0 face samples             : %d\n", length(face_points))
    @printf("Random c2 = c3 = 0 edge samples        : %d\n", length(one_cnot_points))
    @printf("Random lower-boundary samples          : %d\n", length(lower_family))
    @printf("Random upper-boundary samples          : %d\n", length(upper_family))
    @printf("Generic c3 > 0 samples                 : %d\n", length(generic_three_cnot_points))
    @printf("Combined face sample used for checks   : %d\n", length(dense_face_points))
    @printf(
        "Mean chamber (d1^2, d2^2)              : (%.8f, %.8f)\n",
        mean(x_values(chamber_points)),
        mean(y_values(chamber_points)),
    )
    println()

    println("Representative gates:")
    print_point("Identity", identity_gate)
    print_point("CNOT", cnot_gate)
    print_point("iSWAP", iswap_gate)
    print_point("SWAP", swap_gate)
    println()

    println("Numerical verification on the c3 = 0 face:")
    @printf("  min(d1^2 - lower(d2^2))              : %.12e\n", min_lower_gap)
    print_point("Lower-gap argmin", lower_argmin)
    @printf("  min(upper(d2^2) - d1^2)              : %.12e\n", min_upper_gap)
    print_point("Upper-gap argmin", upper_argmin)
    @printf("  mean(d1^2 - lower(d2^2))             : %.12e\n", mean(dense_face_lower_gaps))
    @printf("  mean(upper(d2^2) - d1^2)             : %.12e\n", mean(dense_face_upper_gaps))
    @printf("  max lower-family residual            : %.12e\n", lower_family_residual)
    @printf("  max upper-family residual            : %.12e\n", upper_family_residual)
    println()

    println("Generic-region projection check:")
    @printf("  Generic samples with c3 <= tol       : %d\n", generic_face_violations)
    @printf("  Generic samples whose image lands inside the strip : %d\n", length(generic_projected_overlap))
    println()

    main_png = joinpath(@__DIR__, "exact_cnot_complexity_main.png")
    main_pdf = joinpath(@__DIR__, "exact_cnot_complexity_main.pdf")

    main_figure = make_main_figure(
        chamber_points,
        chamber_two_cnot_points,
        chamber_one_cnot_points,
        identity_gate,
        cnot_gate,
        iswap_gate,
        swap_gate,
    )

    savefig(main_figure, main_png)
    savefig(main_figure, main_pdf)

    println("Saved figures:")
    println("  " * main_png)
    println("  " * main_pdf)
end

main()
