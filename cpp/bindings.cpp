#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "slp_kernel.hpp"
#include "slp_cr_kernel.hpp"
#include "slp_kernel_3d.hpp"
#include "slp_cr_3d_kernel.hpp"

namespace py = pybind11;
using ArrD  = py::array_t<double, py::array::c_style>;
using ArrDC = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrIC = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(_slp_core, m) {
    m.def("compute_dt_1d", [](ArrDC r, ArrDC e, ArrDC u, ArrDC dx, double g, double cfl) {
        return slp::compute_dt_1d(r.data(), e.data(), u.data(), dx.data(), r.size(), g, cfl);
    });
    m.def("step_euler_1d", [](ArrD r, ArrD e, ArrD u, ArrDC dx, double dt, double g, bool per) {
        py::gil_scoped_release rel;
        slp::step_euler_1d(r.mutable_data(), e.mutable_data(), u.mutable_data(), dx.data(), r.size(), dt, g, per);
    });
    m.def("run_euler_1d", [](ArrD r, ArrD e, ArrD u, ArrDC dx, double te, double g, double cfl, bool per) {
        py::gil_scoped_release rel;
        return slp::run_euler_1d(r.mutable_data(), e.mutable_data(), u.mutable_data(), dx.data(), r.size(), te, g, cfl, per);
    });
    m.def("compute_dt_2d", [](ArrDC r, ArrDC e, ArrDC ux, ArrDC uy, ArrDC dx, ArrDC dy, double g, double cfl, bool per) {
        return slp::compute_dt_2d(r.data(), e.data(), ux.data(), uy.data(), dx.data(), dy.data(), r.shape(1), r.shape(0), g, cfl, per);
    });
    m.def("step_euler_2d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrDC dx, ArrDC dy, double dt, double g, bool per) {
        py::gil_scoped_release rel;
        slp::step_euler_2d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), dx.data(), dy.data(), r.shape(1), r.shape(0), dt, g, per);
    });
    m.def("run_euler_2d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrDC dx, ArrDC dy, double te, double g, double cfl, bool per) {
        py::gil_scoped_release rel;
        return slp::run_euler_2d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), dx.data(), dy.data(), r.shape(1), r.shape(0), te, g, cfl, per);
    });
    m.def("compute_dt_cr_2d", [](ArrDC r, ArrDC e, ArrDC ux, ArrDC uy, ArrDC a, ArrDC el, ArrDC en, ArrIC ce, double g, double cfl) {
        return slp::compute_dt_cr_2d(r.data(), e.data(), ux.data(), uy.data(), a.data(), el.data(), en.data(), ce.data(), r.size(), g, cfl);
    });
    m.def("step_euler_cr_2d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrDC a, ArrDC dv, ArrDC el, ArrDC en, ArrIC ec, ArrIC ce, ArrDC cs, double dt, double g) {
        py::gil_scoped_release rel;
        slp::step_euler_cr_2d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), a.data(), dv.data(), el.data(), en.data(), ec.data(), ce.data(), cs.data(), r.size(), ux.size(), dt, g);
    });
    m.def("run_euler_cr_2d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrDC a, ArrDC dv, ArrDC el, ArrDC en, ArrIC ec, ArrIC ce, ArrDC cs, double te, double g, double cfl) {
        py::gil_scoped_release rel;
        return slp::run_euler_cr_2d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), a.data(), dv.data(), el.data(), en.data(), ec.data(), ce.data(), cs.data(), r.size(), ux.size(), te, g, cfl);
    });

    m.def("compute_dt_3d", [](ArrDC r, ArrDC e, ArrDC ux, ArrDC uy, ArrDC uz, ArrDC dx, ArrDC dy, ArrDC dz, double g, double cfl) {
        return slp::compute_dt_3d(r.data(), e.data(), ux.data(), uy.data(), uz.data(), dx.data(), dy.data(), dz.data(), r.shape(2), r.shape(1), r.shape(0), g, cfl);
    });
    m.def("step_euler_3d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrD uz, ArrDC dx, ArrDC dy, ArrDC dz, double dt, double g, bool per) {
        py::gil_scoped_release rel;
        slp::step_euler_3d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), uz.mutable_data(), dx.data(), dy.data(), dz.data(), r.shape(2), r.shape(1), r.shape(0), dt, g, per);
    });
    m.def("run_euler_3d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrD uz, ArrDC dx, ArrDC dy, ArrDC dz, double te, double g, double cfl, bool per) {
        py::gil_scoped_release rel;
        return slp::run_euler_3d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), uz.mutable_data(), dx.data(), dy.data(), dz.data(), r.shape(2), r.shape(1), r.shape(0), te, g, cfl, per);
    });

    m.def("compute_dt_imex_1d", [](ArrDC r, ArrDC e, ArrDC u, ArrDC dx, double g, double cfl) {
        return slp::compute_dt_imex_1d(r.data(), e.data(), u.data(), dx.data(), r.size(), g, cfl);
    });
    m.def("step_euler_imex_1d", [](ArrD r, ArrD e, ArrD u, ArrDC dx, double dt, double g, bool per) {
        py::gil_scoped_release rel;
        slp::step_euler_imex_1d(r.mutable_data(), e.mutable_data(), u.mutable_data(), dx.data(), r.size(), dt, g, per);
    });
    m.def("run_euler_imex_1d", [](ArrD r, ArrD e, ArrD u, ArrDC dx, double te, double g, double cfl, bool per) {
        py::gil_scoped_release rel;
        return slp::run_euler_imex_1d(r.mutable_data(), e.mutable_data(), u.mutable_data(), dx.data(), r.size(), te, g, cfl, per);
    });

    m.def("compute_dt_imex_2d", [](ArrDC r, ArrDC e, ArrDC ux, ArrDC uy, ArrDC dx, ArrDC dy, double g, double cfl) {
        return slp::compute_dt_imex_2d(r.data(), e.data(), ux.data(), uy.data(), dx.data(), dy.data(), r.shape(1), r.shape(0), g, cfl);
    });
    m.def("step_euler_imex_2d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrDC dx, ArrDC dy, double dt, double g, bool per) {
        py::gil_scoped_release rel;
        slp::step_euler_imex_2d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), dx.data(), dy.data(), r.shape(1), r.shape(0), dt, g, per);
    });
    m.def("run_euler_imex_2d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrDC dx, ArrDC dy, double te, double g, double cfl, bool per) {
        py::gil_scoped_release rel;
        return slp::run_euler_imex_2d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), dx.data(), dy.data(), r.shape(1), r.shape(0), te, g, cfl, per);
    });

    m.def("compute_dt_imex_3d", [](ArrDC r, ArrDC e, ArrDC ux, ArrDC uy, ArrDC uz, ArrDC dx, ArrDC dy, ArrDC dz, double g, double cfl) {
        return slp::compute_dt_imex_3d(r.data(), e.data(), ux.data(), uy.data(), uz.data(), dx.data(), dy.data(), dz.data(), r.shape(2), r.shape(1), r.shape(0), g, cfl);
    });
    m.def("step_euler_imex_3d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrD uz, ArrDC dx, ArrDC dy, ArrDC dz, double dt, double g, bool per) {
        py::gil_scoped_release rel;
        slp::step_euler_imex_3d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), uz.mutable_data(), dx.data(), dy.data(), dz.data(), r.shape(2), r.shape(1), r.shape(0), dt, g, per);
    });
    m.def("run_euler_imex_3d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrD uz, ArrDC dx, ArrDC dy, ArrDC dz, double te, double g, double cfl, bool per) {
        py::gil_scoped_release rel;
        return slp::run_euler_imex_3d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), uz.mutable_data(), dx.data(), dy.data(), dz.data(), r.shape(2), r.shape(1), r.shape(0), te, g, cfl, per);
    });

    m.def("compute_dt_cr_3d", [](ArrDC r, ArrDC e, ArrDC ux, ArrDC uy, ArrDC uz, ArrDC cv, ArrDC fa, ArrDC fn, ArrIC cf, double g, double cfl) {
        return slp::compute_dt_cr_3d(r.data(), e.data(), ux.data(), uy.data(), uz.data(), cv.data(), fa.data(), fn.data(), cf.data(), r.size(), g, cfl);
    });
    m.def("step_euler_cr_3d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrD uz, ArrDC cv, ArrDC dv, ArrDC fa, ArrDC fn, ArrIC fc, ArrIC cf, ArrDC cfs, double dt, double g) {
        py::gil_scoped_release rel;
        slp::step_euler_cr_3d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), uz.mutable_data(), cv.data(), dv.data(), fa.data(), fn.data(), fc.data(), cf.data(), cfs.data(), r.size(), ux.size(), dt, g);
    });
    m.def("run_euler_cr_3d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrD uz, ArrDC cv, ArrDC dv, ArrDC fa, ArrDC fn, ArrIC fc, ArrIC cf, ArrDC cfs, double te, double g, double cfl) {
        py::gil_scoped_release rel;
        return slp::run_euler_cr_3d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), uz.mutable_data(), cv.data(), dv.data(), fa.data(), fn.data(), fc.data(), cf.data(), cfs.data(), r.size(), ux.size(), te, g, cfl);
    });
    m.def("compute_dt_imex_cr_2d", [](ArrDC r, ArrDC e, ArrDC ux, ArrDC uy, ArrDC a, ArrDC el, ArrDC en, ArrIC ce, double g, double cfl) {
        return slp::compute_dt_imex_cr_2d(r.data(), e.data(), ux.data(), uy.data(), a.data(), el.data(), en.data(), ce.data(), r.size(), g, cfl);
    });
    m.def("step_euler_imex_cr_2d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrDC a, ArrDC dv, ArrDC el, ArrDC en, ArrIC ec, ArrIC ce, ArrDC cs, double dt, double g) {
        py::gil_scoped_release rel;
        slp::step_euler_imex_cr_2d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), a.data(), dv.data(), el.data(), en.data(), ec.data(), ce.data(), cs.data(), r.size(), ux.size(), dt, g);
    });
    m.def("run_euler_imex_cr_2d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrDC a, ArrDC dv, ArrDC el, ArrDC en, ArrIC ec, ArrIC ce, ArrDC cs, double te, double g, double cfl) {
        py::gil_scoped_release rel;
        return slp::run_euler_imex_cr_2d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), a.data(), dv.data(), el.data(), en.data(), ec.data(), ce.data(), cs.data(), r.size(), ux.size(), te, g, cfl);
    });
    m.def("compute_dt_imex_cr_3d", [](ArrDC r, ArrDC e, ArrDC ux, ArrDC uy, ArrDC uz, ArrDC cv, ArrDC fa, ArrDC fn, ArrIC cf, double g, double cfl) {
        return slp::compute_dt_imex_cr_3d(r.data(), e.data(), ux.data(), uy.data(), uz.data(), cv.data(), fa.data(), fn.data(), cf.data(), r.size(), g, cfl);
    });
    m.def("step_euler_imex_cr_3d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrD uz, ArrDC cv, ArrDC dv, ArrDC fa, ArrDC fn, ArrIC fc, ArrIC cf, ArrDC cfs, double dt, double g) {
        py::gil_scoped_release rel;
        slp::step_euler_imex_cr_3d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), uz.mutable_data(), cv.data(), dv.data(), fa.data(), fn.data(), fc.data(), cf.data(), cfs.data(), r.size(), ux.size(), dt, g);
    });
    m.def("run_euler_imex_cr_3d", [](ArrD r, ArrD e, ArrD ux, ArrD uy, ArrD uz, ArrDC cv, ArrDC dv, ArrDC fa, ArrDC fn, ArrIC fc, ArrIC cf, ArrDC cfs, double te, double g, double cfl) {
        py::gil_scoped_release rel;
        return slp::run_euler_imex_cr_3d(r.mutable_data(), e.mutable_data(), ux.mutable_data(), uy.mutable_data(), uz.mutable_data(), cv.data(), dv.data(), fa.data(), fn.data(), fc.data(), cf.data(), cfs.data(), r.size(), ux.size(), te, g, cfl);
    });
}
