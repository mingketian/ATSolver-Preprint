// Genuine MFEM assembly, never a solver. Export the interior Q1 system and load.
#include "mfem.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if MFEM_VERSION != 40800
#error "The study assembler requires MFEM 4.8"
#endif
static_assert(std::is_same<mfem::real_t, double>::value, "float64 is required");

int main(int argc, char **argv) {
  try {
    std::string family, output;
    int cells = 0;
    double anisotropy = 0.001, angle = std::acos(-1.0) / 4.0;
    double diffusion = 0.01, velocity_x = 1.0, velocity_y = 0.5;
    bool anisotropy_requested = false, advection_requested = false;
    for (int arg = 1; arg < argc; ++arg) {
      const std::string flag(argv[arg]);
      if (flag == "--version") { std::cout << "MFEM 4.8\n"; return 0; }
      if (arg + 1 == argc) { throw std::runtime_error("missing argument value"); }
      if (flag == "--family") { family = argv[++arg]; }
      else if (flag == "--cells") { cells = std::stoi(argv[++arg]); }
      else if (flag == "--output") { output = argv[++arg]; }
      else if (flag == "--anisotropy") {
        anisotropy = std::stod(argv[++arg]); anisotropy_requested = true;
      }
      else if (flag == "--angle") {
        angle = std::stod(argv[++arg]); anisotropy_requested = true;
      }
      else if (flag == "--diffusion") {
        diffusion = std::stod(argv[++arg]); advection_requested = true;
      }
      else if (flag == "--velocity-x") {
        velocity_x = std::stod(argv[++arg]); advection_requested = true;
      }
      else if (flag == "--velocity-y") {
        velocity_y = std::stod(argv[++arg]); advection_requested = true;
      }
      else { throw std::runtime_error("unknown argument: " + flag); }
    }
    if (cells < 2 || output.empty() ||
        (family != "poisson3d" && family != "anisodiff3d" && family != "advdiff2d")) {
      throw std::runtime_error("use --family poisson3d|anisodiff3d|advdiff2d --cells >=2 --output DIR");
    }
    if ((anisotropy_requested && family != "anisodiff3d") ||
        (advection_requested && family != "advdiff2d")) {
      throw std::runtime_error("coefficients must belong to the selected PDE family");
    }
    if (!std::isfinite(anisotropy) || anisotropy <= 0.0 || !std::isfinite(angle) ||
        !std::isfinite(diffusion) || diffusion <= 0.0 ||
        !std::isfinite(velocity_x) || !std::isfinite(velocity_y)) {
      throw std::runtime_error("coefficients must be finite; anisotropy and diffusion must be positive");
    }
    const int dim = family == "advdiff2d" ? 2 : 3;
    mfem::Mesh mesh = dim == 3
      ? mfem::Mesh::MakeCartesian3D(cells, cells, cells, mfem::Element::HEXAHEDRON,
                                    1.0, 1.0, 1.0, false)
      : mfem::Mesh::MakeCartesian2D(cells, cells, mfem::Element::QUADRILATERAL,
                                    true, 1.0, 1.0, false);
    mfem::H1_FECollection collection(1, dim);
    mfem::FiniteElementSpace space(&mesh, &collection);
    mfem::Array<int> boundary(mesh.bdr_attributes.Max()), essential;
    boundary = 1;
    space.GetEssentialTrueDofs(boundary, essential);

    mfem::ConstantCoefficient one(1.0), epsilon(diffusion);
    mfem::Vector velocity(2);
    velocity[0] = velocity_x; velocity[1] = velocity_y;
    mfem::VectorConstantCoefficient beta(velocity);
    // R_y(angle) diag(1,1,anisotropy) R_y(angle)^T; constant SPD diffusion.
    mfem::DenseMatrix tensor(3);
    tensor = 0.0;
    const double cosine = std::cos(angle), sine = std::sin(angle);
    tensor(0,0) = cosine * cosine + anisotropy * sine * sine;
    tensor(2,2) = sine * sine + anisotropy * cosine * cosine;
    tensor(1,1) = 1.0;
    tensor(0,2) = tensor(2,0) = (anisotropy - 1.0) * sine * cosine;
    mfem::MatrixConstantCoefficient diffusion_tensor(tensor);

    mfem::BilinearForm form(&space);
    if (family == "anisodiff3d") {
      form.AddDomainIntegrator(new mfem::DiffusionIntegrator(diffusion_tensor));
    } else {
      form.AddDomainIntegrator(new mfem::DiffusionIntegrator(dim == 2 ? epsilon : one));
    }
    if (family == "advdiff2d") {
      form.AddDomainIntegrator(new mfem::ConvectionIntegrator(beta));
    }
    mfem::LinearForm load(&space);
    load.AddDomainIntegrator(new mfem::DomainLFIntegrator(one));
    form.Assemble();
    form.Finalize();
    load.Assemble();

    // Homogeneous Dirichlet elimination: remove the same boundary rows/columns.
    // Boundary values are zero, so the interior physical RHS needs no correction.
    std::vector<int> interior(space.GetVSize(), 0);
    for (int dof : essential) { interior[dof] = -1; }
    int count = 0;
    for (int &dof : interior) { if (dof == 0) { dof = count++; } }
    const mfem::SparseMatrix &matrix = form.SpMat();
    const int *starts = matrix.GetI(), *columns = matrix.GetJ();
    const mfem::real_t *values = matrix.GetData();
    std::size_t nnz = 0;
    for (int row = 0; row < matrix.Height(); ++row) {
      if (interior[row] < 0) { continue; }
      for (int entry = starts[row]; entry < starts[row + 1]; ++entry) {
        if (interior[columns[entry]] >= 0 && values[entry] != 0.0) { ++nnz; }
      }
    }
    const std::filesystem::path directory(output);
    std::filesystem::create_directories(directory);
    std::ofstream matrix_file(directory / "matrix.mtx"), rhs_file(directory / "rhs.txt");
    matrix_file.exceptions(std::ios::failbit | std::ios::badbit);
    rhs_file.exceptions(std::ios::failbit | std::ios::badbit);
    matrix_file << "%%MatrixMarket matrix coordinate real general\n"
                << count << ' ' << count << ' ' << nnz << '\n' << std::setprecision(17);
    rhs_file << std::setprecision(17);
    for (int row = 0; row < matrix.Height(); ++row) {
      if (interior[row] < 0) { continue; }
      rhs_file << load[row] << '\n';
      for (int entry = starts[row]; entry < starts[row + 1]; ++entry) {
        const int column = interior[columns[entry]];
        if (column >= 0 && values[entry] != 0.0) {
          matrix_file << interior[row] + 1 << ' ' << column + 1 << ' ' << values[entry] << '\n';
        }
      }
    }
    matrix_file.close(); rhs_file.close();
    std::ofstream metadata(directory / "metadata.json");
    metadata.exceptions(std::ios::failbit | std::ios::badbit);
    metadata << std::setprecision(17)
      << "{\n  \"generator\": \"atsolver-mfem-assemble-v1\",\n"
      << "  \"mfem_version\": \"4.8\",\n  \"family\": \"" << family << "\",\n"
      << "  \"cells_per_axis\": " << cells << ",\n  \"dimension\": " << dim << ",\n"
      << "  \"order\": 1,\n  \"boundary\": \"homogeneous_dirichlet_interior_dofs\",\n"
      << "  \"element_ordering\": \"lexicographic\",\n"
      << "  \"load\": \"constant_one\",\n  \"scalar_type\": \"float64\",\n"
      << "  \"anisotropy_ratio\": " << anisotropy << ",\n  \"rotation_y_radians\": " << angle << ",\n"
      << "  \"advection_diffusion\": " << diffusion << ",\n"
      << "  \"advection_velocity\": [" << velocity_x << ", " << velocity_y << "],\n"
      << "  \"n\": " << count << ",\n  \"nnz\": " << nnz << "\n}\n";
    metadata.close();
    std::cout << family << " cells=" << cells << " interior_dofs=" << count
              << " nnz=" << nnz << " (assembly only)\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
