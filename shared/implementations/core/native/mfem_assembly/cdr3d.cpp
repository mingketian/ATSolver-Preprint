#include "mfem.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if MFEM_VERSION != 40800
#error "The study assembler requires MFEM 4.8"
#endif
static_assert(std::is_same<mfem::real_t, double>::value, "float64 is required");

namespace {

struct Field {
  int G = 0;
  std::vector<double> v;
  void load(const std::string &path, int grid) {
    G = grid;
    const std::size_t count = static_cast<std::size_t>(G) * G * G;
    v.resize(count);
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open field " + path); }
    in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(count * sizeof(double)));
    if (static_cast<std::size_t>(in.gcount()) != count * sizeof(double)) {
      throw std::runtime_error("field file has the wrong size: " + path);
    }
  }
  bool empty() const { return G == 0; }
  double eval(const double *x, double *grad) const {
    if (G == 0) { if (grad) { grad[0] = grad[1] = grad[2] = 0.0; } return 0.0; }
    int idx[3]; double t[3];
    for (int d = 0; d < 3; ++d) {
      double u = std::min(std::max(x[d], 0.0), 1.0) * (G - 1);
      int i = static_cast<int>(std::floor(u));
      if (i > G - 2) { i = G - 2; }
      if (i < 0) { i = 0; }
      idx[d] = i; t[d] = u - i;
    }
    auto at = [&](int a, int b, int c) {
      return v[(static_cast<std::size_t>(idx[2] + c) * G + (idx[1] + b)) * G + (idx[0] + a)];
    };
    double value = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
    for (int c = 0; c < 2; ++c) {
      const double wz = c ? t[2] : 1.0 - t[2], dz = c ? 1.0 : -1.0;
      for (int b = 0; b < 2; ++b) {
        const double wy = b ? t[1] : 1.0 - t[1], dy = b ? 1.0 : -1.0;
        for (int a = 0; a < 2; ++a) {
          const double wx = a ? t[0] : 1.0 - t[0], dx = a ? 1.0 : -1.0;
          const double f = at(a, b, c);
          value += wx * wy * wz * f;
          gx += dx * wy * wz * f;
          gy += wx * dy * wz * f;
          gz += wx * wy * dz * f;
        }
      }
    }
    if (grad) {
      const double s = static_cast<double>(G - 1);
      grad[0] = gx * s; grad[1] = gy * s; grad[2] = gz * s;
    }
    return value;
  }
};

struct Params {
  std::string coef_mode = "log";
  double a0 = 1.0, gamma = 0.0, delta = 0.0;
  double eta = 1.0, rot_y = 0.0, rot_z = 0.0;
  double beta[3] = {0.0, 0.0, 0.0};
  double mu = 0.0;
  double h = 0.0;
  bool supg = false;
  bool supg_full_residual = true;
  Field g, q;
  double Dhat[3][3];

  void build_tensor() {
    const double cy = std::cos(rot_y), sy = std::sin(rot_y);
    const double cz = std::cos(rot_z), sz = std::sin(rot_z);
    const double Ry[3][3] = {{cy, 0, sy}, {0, 1, 0}, {-sy, 0, cy}};
    const double Rz[3][3] = {{cz, -sz, 0}, {sz, cz, 0}, {0, 0, 1}};
    double R[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        R[i][j] = 0.0;
        for (int k = 0; k < 3; ++k) { R[i][j] += Rz[i][k] * Ry[k][j]; }
      }
    }
    const double lam[3] = {1.0, 1.0, 1.0 / eta};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        Dhat[i][j] = 0.0;
        for (int k = 0; k < 3; ++k) { Dhat[i][j] += R[i][k] * lam[k] * R[j][k]; }
      }
    }
  }
  double a(const double *x, double *grad_a) const {
    double gg[3];
    const double gv = g.eval(x, gg);
    const double th = std::tanh(gv), sech2 = 1.0 - th * th;
    double value, dadg;
    if (coef_mode == "log") {
      value = a0 * std::exp(gamma * th);
      dadg = value * gamma * sech2;
    } else {
      value = a0 * (1.0 + delta * th);
      dadg = a0 * delta * sech2;
    }
    if (grad_a) { for (int d = 0; d < 3; ++d) { grad_a[d] = dadg * gg[d]; } }
    return value;
  }
  double w(const double *x) const { return 1.0 + 0.2 * std::tanh(q.eval(x, nullptr)); }
  double speed() const { return std::sqrt(beta[0] * beta[0] + beta[1] * beta[1] + beta[2] * beta[2]); }
  double bDb(double aval) const {
    const double s = speed();
    if (s == 0.0) { return 0.0; }
    double acc = 0.0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) { acc += beta[i] * Dhat[i][j] * beta[j]; }
    }
    return aval * acc / (s * s);
  }
  double tau(double aval, double *pe_out = nullptr) const {
    const double s = speed();
    if (!supg || s == 0.0) { if (pe_out) { *pe_out = 0.0; } return 0.0; }
    const double pe = s * h / (2.0 * bDb(aval));
    if (pe_out) { *pe_out = pe; }
    const double pe2 = pe * pe;
    const double langevin = pe < 1.0e-3
      ? pe * (1.0 / 3.0 + pe2 * (-1.0 / 45.0 + 2.0 * pe2 / 945.0))
      : 1.0 / std::tanh(pe) - 1.0 / pe;
    return h / (2.0 * s) * langevin;
  }
};

class DiffusionTensorCoefficient : public mfem::MatrixCoefficient {
 public:
  explicit DiffusionTensorCoefficient(const Params &p) : mfem::MatrixCoefficient(3), p_(p) {}
  void Eval(mfem::DenseMatrix &K, mfem::ElementTransformation &T,
            const mfem::IntegrationPoint &ip) override {
    double xv[3]; mfem::Vector x(xv, 3);
    T.Transform(ip, x);
    const double aval = p_.a(xv, nullptr);
    K.SetSize(3);
    for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) { K(i, j) = aval * p_.Dhat[i][j]; } }
  }
 private:
  const Params &p_;
};

class ReactionCoefficient : public mfem::Coefficient {
 public:
  ReactionCoefficient(const Params &p, double scale) : p_(p), scale_(scale) {}
  double Eval(mfem::ElementTransformation &T, const mfem::IntegrationPoint &ip) override {
    double xv[3]; mfem::Vector x(xv, 3);
    T.Transform(ip, x);
    return scale_ * p_.w(xv);
  }
 private:
  const Params &p_;
  double scale_;
};

struct Forcing {
  std::string kind;
  double c[3] = {0.5, 0.5, 0.5};
  double s = 0.1, amp = 1.0;
  const Params *p = nullptr;
  double eval(const double *x) const {
    if (kind == "const") { return amp; }
    if (kind == "mms") {
      const double pi = std::acos(-1.0);
      const double sx = std::sin(pi * x[0]), sy = std::sin(pi * x[1]), sz = std::sin(pi * x[2]);
      const double cx = std::cos(pi * x[0]), cy = std::cos(pi * x[1]), cz = std::cos(pi * x[2]);
      const double u = amp * sx * sy * sz;
      const double g[3] = {amp * pi * cx * sy * sz, amp * pi * sx * cy * sz, amp * pi * sx * sy * cz};
      const double H[3][3] = {
        {-pi * pi * u, amp * pi * pi * cx * cy * sz, amp * pi * pi * cx * sy * cz},
        {amp * pi * pi * cx * cy * sz, -pi * pi * u, amp * pi * pi * sx * cy * cz},
        {amp * pi * pi * cx * sy * cz, amp * pi * pi * sx * cy * cz, -pi * pi * u}};
      double ga[3];
      const double aval = p->a(x, ga);
      double divflux = 0.0;
      for (int i = 0; i < 3; ++i) {
        double dg = 0.0;
        for (int j = 0; j < 3; ++j) { dg += p->Dhat[i][j] * g[j]; divflux += aval * p->Dhat[i][j] * H[i][j]; }
        divflux += ga[i] * dg;
      }
      return -divflux + p->beta[0] * g[0] + p->beta[1] * g[1] + p->beta[2] * g[2] - p->mu * p->w(x) * u;
    }
    const double r2 = (x[0] - c[0]) * (x[0] - c[0]) + (x[1] - c[1]) * (x[1] - c[1]) +
                      (x[2] - c[2]) * (x[2] - c[2]);
    return amp * std::exp(-r2 / (2.0 * s * s));
  }
};

class ForcingCoefficient : public mfem::Coefficient {
 public:
  explicit ForcingCoefficient(const Forcing &f) : f_(f) {}
  double Eval(mfem::ElementTransformation &T, const mfem::IntegrationPoint &ip) override {
    double xv[3]; mfem::Vector x(xv, 3);
    T.Transform(ip, x);
    return f_.eval(xv);
  }
 private:
  const Forcing &f_;
};

const mfem::IntegrationRule &supg_rule(const mfem::FiniteElement &el) {
  return mfem::IntRules.Get(el.GetGeomType(), 2 * el.GetOrder() + 3);
}

void q1_phys_hessian(const mfem::FiniteElement &el, mfem::ElementTransformation &T,
                     const mfem::IntegrationPoint &ip, mfem::DenseMatrix &hess) {
  const int nd = el.GetDof();
  const double eps = 0.125;
  mfem::DenseMatrix dp(nd, 3), dm(nd, 3);
  double Href[64][3][3];
  if (nd > 64) { throw std::runtime_error("q1_phys_hessian supports Q1 only"); }
  for (int k = 0; k < 3; ++k) {
    mfem::IntegrationPoint a = ip, b = ip;
    double *ca = k == 0 ? &a.x : (k == 1 ? &a.y : &a.z);
    double *cb = k == 0 ? &b.x : (k == 1 ? &b.y : &b.z);
    *ca += eps; *cb -= eps;
    el.CalcDShape(a, dp);
    el.CalcDShape(b, dm);
    for (int i = 0; i < nd; ++i) {
      for (int l = 0; l < 3; ++l) { Href[i][k][l] = (dp(i, l) - dm(i, l)) / (2.0 * eps); }
    }
  }
  const mfem::DenseMatrix &Jinv = T.InverseJacobian();
  hess.SetSize(nd, 6);
  const int pairs[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  for (int i = 0; i < nd; ++i) {
    for (int c = 0; c < 6; ++c) {
      const int r = pairs[c][0], s = pairs[c][1];
      double acc = 0.0;
      for (int k = 0; k < 3; ++k) {
        for (int l = 0; l < 3; ++l) { acc += Jinv(k, r) * Href[i][k][l] * Jinv(l, s); }
      }
      hess(i, c) = acc;
    }
  }
}

class SUPGIntegrator : public mfem::BilinearFormIntegrator {
 public:
  explicit SUPGIntegrator(const Params &p) : p_(p) {}
  double tau_min = 1e300, tau_max = 0.0, pe_min = 1e300, pe_max = 0.0;
  void AssembleElementMatrix(const mfem::FiniteElement &el, mfem::ElementTransformation &T,
                             mfem::DenseMatrix &elmat) override {
    const int nd = el.GetDof();
    mfem::Vector shape(nd), sv(nd), Lu(nd);
    mfem::DenseMatrix dshape(nd, 3), hess(nd, 6);
    elmat.SetSize(nd);
    elmat = 0.0;
    const auto &D = p_.Dhat;
    for (int q = 0; q < supg_rule(el).GetNPoints(); ++q) {
      const mfem::IntegrationPoint &ip = supg_rule(el).IntPoint(q);
      T.SetIntPoint(&ip);
      el.CalcPhysShape(T, shape);
      el.CalcPhysDShape(T, dshape);
      q1_phys_hessian(el, T, ip, hess);
      double xv[3]; mfem::Vector x(xv, 3);
      T.Transform(ip, x);
      double ga[3];
      const double aval = p_.a(xv, ga);
      double pe = 0.0;
      const double tau = p_.tau(aval, &pe);
      tau_min = std::min(tau_min, tau); tau_max = std::max(tau_max, tau);
      pe_min = std::min(pe_min, pe); pe_max = std::max(pe_max, pe);
      const double wq = ip.weight * T.Weight();
      const double reaction = p_.mu * p_.w(xv);
      for (int i = 0; i < nd; ++i) {
        const double gx = dshape(i, 0), gy = dshape(i, 1), gz = dshape(i, 2);
        sv(i) = p_.beta[0] * gx + p_.beta[1] * gy + p_.beta[2] * gz;
        double dg[3] = {D[0][0] * gx + D[0][1] * gy + D[0][2] * gz,
                        D[1][0] * gx + D[1][1] * gy + D[1][2] * gz,
                        D[2][0] * gx + D[2][1] * gy + D[2][2] * gz};
        const double adv = ga[0] * dg[0] + ga[1] * dg[1] + ga[2] * dg[2];
        const double ddot = D[0][0] * hess(i, 0) + D[1][1] * hess(i, 3) + D[2][2] * hess(i, 5) +
                            2.0 * (D[0][1] * hess(i, 1) + D[0][2] * hess(i, 2) + D[1][2] * hess(i, 4));
        Lu(i) = p_.supg_full_residual ? sv(i) - adv - aval * ddot - reaction * shape(i) : sv(i);
      }
      for (int j = 0; j < nd; ++j) {
        const double tj = wq * tau * sv(j);
        if (tj == 0.0) { continue; }
        for (int i = 0; i < nd; ++i) {
          elmat(j, i) += tj * Lu(i);
        }
      }
    }
  }
 private:
  const Params &p_;
};

class SUPGLoadIntegrator : public mfem::LinearFormIntegrator {
 public:
  SUPGLoadIntegrator(const Params &p, const Forcing &f) : p_(p), f_(f) {}
  void AssembleRHSElementVect(const mfem::FiniteElement &el, mfem::ElementTransformation &T,
                              mfem::Vector &elvect) override {
    const int nd = el.GetDof();
    mfem::DenseMatrix dshape(nd, 3);
    elvect.SetSize(nd);
    elvect = 0.0;
    for (int q = 0; q < supg_rule(el).GetNPoints(); ++q) {
      const mfem::IntegrationPoint &ip = supg_rule(el).IntPoint(q);
      T.SetIntPoint(&ip);
      el.CalcPhysDShape(T, dshape);
      double xv[3]; mfem::Vector x(xv, 3);
      T.Transform(ip, x);
      const double aval = p_.a(xv, nullptr);
      const double tau = p_.tau(aval);
      const double fq = f_.eval(xv) * tau * ip.weight * T.Weight();
      for (int i = 0; i < nd; ++i) {
        elvect(i) += fq * (p_.beta[0] * dshape(i, 0) + p_.beta[1] * dshape(i, 1) + p_.beta[2] * dshape(i, 2));
      }
    }
  }
  using mfem::LinearFormIntegrator::AssembleRHSElementVect;
 private:
  const Params &p_;
  const Forcing &f_;
};

template <typename T>
void write_raw(const std::filesystem::path &path, const std::vector<T> &values) {
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.write(reinterpret_cast<const char *>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(T)));
}

}

int main(int argc, char **argv) {
  try {
    Params p;
    int cells = 0, grid = 0;
    std::string output, mode = "full", field_g, field_q, forcing_path;
    bool coords = false;
    for (int arg = 1; arg < argc; ++arg) {
      const std::string flag(argv[arg]);
      if (flag == "--version") { std::cout << "MFEM 4.8 cdr3d-v1\n"; return 0; }
      if (arg + 1 == argc) { throw std::runtime_error("missing value for " + flag); }
      const std::string value(argv[++arg]);
      if (flag == "--cells") { cells = std::stoi(value); }
      else if (flag == "--output") { output = value; }
      else if (flag == "--mode") { mode = value; }
      else if (flag == "--grid") { grid = std::stoi(value); }
      else if (flag == "--field-g") { field_g = value; }
      else if (flag == "--field-q") { field_q = value; }
      else if (flag == "--coef-mode") { p.coef_mode = value; }
      else if (flag == "--a0") { p.a0 = std::stod(value); }
      else if (flag == "--gamma") { p.gamma = std::stod(value); }
      else if (flag == "--delta") { p.delta = std::stod(value); }
      else if (flag == "--eta") { p.eta = std::stod(value); }
      else if (flag == "--rot-y") { p.rot_y = std::stod(value); }
      else if (flag == "--rot-z") { p.rot_z = std::stod(value); }
      else if (flag == "--beta-x") { p.beta[0] = std::stod(value); }
      else if (flag == "--beta-y") { p.beta[1] = std::stod(value); }
      else if (flag == "--beta-z") { p.beta[2] = std::stod(value); }
      else if (flag == "--mu") { p.mu = std::stod(value); }
      else if (flag == "--supg") { p.supg = std::stoi(value) != 0; }
      else if (flag == "--supg-residual") {
        if (value != "full" && value != "streamline") { throw std::runtime_error("--supg-residual full|streamline"); }
        p.supg_full_residual = value == "full";
      }
      else if (flag == "--forcing") { forcing_path = value; }
      else if (flag == "--coords") { coords = std::stoi(value) != 0; }
      else { throw std::runtime_error("unknown argument: " + flag); }
    }
    if (cells < 2 || output.empty() || grid < 2 || field_g.empty()) {
      throw std::runtime_error("need --cells >=2 --output DIR --grid G --field-g PATH");
    }
    if (mode != "full" && mode != "stiffness" && mode != "mass") {
      throw std::runtime_error("--mode must be full|stiffness|mass");
    }
    if (p.coef_mode != "log" && p.coef_mode != "additive") {
      throw std::runtime_error("--coef-mode must be log|additive");
    }
    if (p.coef_mode == "additive" && !(p.delta >= 0.0 && p.delta < 1.0)) {
      throw std::runtime_error("additive mode needs 0 <= delta < 1 for positivity");
    }
    if (!(p.a0 > 0.0) || !(p.eta >= 1.0) || !std::isfinite(p.gamma) || !std::isfinite(p.mu)) {
      throw std::runtime_error("need a0 > 0, eta >= 1, finite gamma and mu");
    }
    p.g.load(field_g, grid);
    if (!field_q.empty()) { p.q.load(field_q, grid); }
    p.h = 1.0 / cells;
    p.build_tensor();

    std::vector<Forcing> forcings;
    if (!forcing_path.empty()) {
      std::ifstream in(forcing_path);
      if (!in) { throw std::runtime_error("cannot open forcing file"); }
      std::string line;
      while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') { continue; }
        std::istringstream ls(line);
        Forcing f; ls >> f.kind;
        f.p = &p;
        if (f.kind == "const" || f.kind == "mms") { ls >> f.amp; }
        else if (f.kind == "bump") { ls >> f.c[0] >> f.c[1] >> f.c[2] >> f.s >> f.amp; }
        else { throw std::runtime_error("unknown forcing kind " + f.kind); }
        if (!ls) { throw std::runtime_error("bad forcing line: " + line); }
        forcings.push_back(f);
      }
    }

    mfem::Mesh mesh = mfem::Mesh::MakeCartesian3D(cells, cells, cells, mfem::Element::HEXAHEDRON,
                                                  1.0, 1.0, 1.0, false);
    mfem::H1_FECollection collection(1, 3);
    mfem::FiniteElementSpace space(&mesh, &collection);
    mfem::Array<int> boundary(mesh.bdr_attributes.Max()), essential;
    boundary = 1;
    space.GetEssentialTrueDofs(boundary, essential);

    DiffusionTensorCoefficient diffusion(p);
    mfem::Vector velocity(3);
    for (int d = 0; d < 3; ++d) { velocity[d] = p.beta[d]; }
    mfem::VectorConstantCoefficient beta(velocity);
    ReactionCoefficient minus_mu_w(p, -p.mu), weight(p, 1.0);
    SUPGIntegrator *supg = nullptr;

    mfem::BilinearForm form(&space);
    if (mode == "mass") {
      form.AddDomainIntegrator(new mfem::MassIntegrator(weight));
    } else {
      form.AddDomainIntegrator(new mfem::DiffusionIntegrator(diffusion));
      if (mode == "full") {
        if (p.speed() > 0.0) { form.AddDomainIntegrator(new mfem::ConvectionIntegrator(beta)); }
        if (p.mu != 0.0) { form.AddDomainIntegrator(new mfem::MassIntegrator(minus_mu_w)); }
        if (p.supg && p.speed() > 0.0) {
          supg = new SUPGIntegrator(p);
          form.AddDomainIntegrator(supg);
        }
      }
    }
    form.Assemble();
    form.Finalize();

    std::vector<int> interior(space.GetVSize(), 0);
    for (int dof : essential) { interior[dof] = -1; }
    int count = 0;
    for (int &dof : interior) { if (dof == 0) { dof = count++; } }
    const mfem::SparseMatrix &matrix = form.SpMat();
    const int *starts = matrix.GetI(), *columns = matrix.GetJ();
    const mfem::real_t *values = matrix.GetData();
    std::vector<std::int64_t> indptr; indptr.reserve(count + 1);
    std::vector<std::int64_t> indices;
    std::vector<double> data;
    indptr.push_back(0);
    for (int row = 0; row < matrix.Height(); ++row) {
      if (interior[row] < 0) { continue; }
      for (int entry = starts[row]; entry < starts[row + 1]; ++entry) {
        const int column = interior[columns[entry]];
        if (column >= 0 && values[entry] != 0.0) {
          indices.push_back(column);
          data.push_back(values[entry]);
        }
      }
      indptr.push_back(static_cast<std::int64_t>(indices.size()));
    }
    const std::filesystem::path directory(output);
    std::filesystem::create_directories(directory);
    write_raw(directory / "indptr.bin", indptr);
    write_raw(directory / "indices.bin", indices);
    write_raw(directory / "data.bin", data);

    std::vector<double> rhs;
    if (mode == "full" && !forcings.empty()) {
      rhs.reserve(forcings.size() * static_cast<std::size_t>(count));
      for (const Forcing &f : forcings) {
        ForcingCoefficient fc(f);
        mfem::LinearForm load(&space);
        load.AddDomainIntegrator(new mfem::DomainLFIntegrator(fc));
        if (p.supg && p.speed() > 0.0) { load.AddDomainIntegrator(new SUPGLoadIntegrator(p, f)); }
        load.Assemble();
        for (int row = 0; row < space.GetVSize(); ++row) {
          if (interior[row] >= 0) { rhs.push_back(load[row]); }
        }
      }
      write_raw(directory / "rhs.bin", rhs);
    }
    if (coords) {
      std::vector<double> xyz(static_cast<std::size_t>(count) * 3);
      for (int d = 0; d < 3; ++d) {
        mfem::FunctionCoefficient coordinate([d](const mfem::Vector &x) { return x[d]; });
        mfem::GridFunction gf(&space);
        gf.ProjectCoefficient(coordinate);
        for (int row = 0; row < space.GetVSize(); ++row) {
          if (interior[row] >= 0) { xyz[static_cast<std::size_t>(interior[row]) * 3 + d] = gf[row]; }
        }
      }
      write_raw(directory / "coords.bin", xyz);
    }
    std::ofstream metadata(directory / "metadata.json");
    metadata.exceptions(std::ios::failbit | std::ios::badbit);
    metadata << std::setprecision(17)
      << "{\n  \"generator\": \"atsolver-mfem-cdr3d-v1\",\n  \"mfem_version\": \"4.8\",\n"
      << "  \"mode\": \"" << mode << "\",\n  \"cells_per_axis\": " << cells << ",\n"
      << "  \"order\": 1,\n  \"boundary\": \"homogeneous_dirichlet_interior_dofs\",\n"
      << "  \"coef_mode\": \"" << p.coef_mode << "\",\n  \"a0\": " << p.a0 << ",\n"
      << "  \"gamma\": " << p.gamma << ",\n  \"delta\": " << p.delta << ",\n"
      << "  \"eta\": " << p.eta << ",\n  \"rot_y\": " << p.rot_y << ",\n  \"rot_z\": " << p.rot_z << ",\n"
      << "  \"beta\": [" << p.beta[0] << ", " << p.beta[1] << ", " << p.beta[2] << "],\n"
      << "  \"mu\": " << p.mu << ",\n  \"supg\": " << (p.supg && p.speed() > 0.0 ? "true" : "false") << ",\n"
      << "  \"supg_form\": \"" << (p.supg_full_residual ? "residual_consistent_full_diffusion_reaction" : "streamline_only_ablation") << "\",\n"
      << "  \"supg_h\": " << p.h << ",\n";
    if (supg) {
      metadata << "  \"supg_tau_min\": " << supg->tau_min << ",\n  \"supg_tau_max\": " << supg->tau_max << ",\n"
               << "  \"cell_peclet_min\": " << supg->pe_min << ",\n  \"cell_peclet_max\": " << supg->pe_max << ",\n";
    }
    metadata << "  \"forcing_count\": " << (mode == "full" ? forcings.size() : 0) << ",\n"
             << "  \"n\": " << count << ",\n  \"nnz\": " << data.size() << "\n}\n";
    metadata.close();
    std::cout << "cdr3d mode=" << mode << " cells=" << cells << " n=" << count
              << " nnz=" << data.size() << " forcings=" << forcings.size() << "\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
