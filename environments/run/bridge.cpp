#include "environments/run/run.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>

namespace py = pybind11;
using stsrl::run::Run;

PYBIND11_MODULE(_run_env, m) {
    py::class_<Run>(m, "Run")
        .def(py::init([](const std::string& position) { return Run(nlohmann::json::parse(position)); }))
        .def(py::init<std::uint64_t>())
        .def("restore", [](Run& run, const std::vector<std::uint32_t>& prefix) { run.restore(prefix); })
        .def("step", &Run::step)
        .def("options", [](const Run& run) {
            auto opts = run.options();
            py::array_t<float> state(opts.state.size());
            std::ranges::copy(opts.state, state.mutable_data());
            py::array_t<float> actions({py::ssize_t(opts.actions.size()), py::ssize_t(6)});
            auto* to = actions.mutable_data();
            for (const auto& row : opts.actions)
                to = std::ranges::copy(row, to).out;
            return py::make_tuple(std::move(state), std::move(actions), opts.preferred);
        })
        .def("combat_tokens", [](const Run& run, std::string_view encoding) {
            auto tokens = run.combat_tokens(stsrl::nn::encoding_from_name(encoding));
            py::array_t<float> out({py::ssize_t(tokens.data.size() / stsrl::nn::width),
                                    py::ssize_t(stsrl::nn::width)});
            std::ranges::copy(tokens.data, out.mutable_data());
            return py::make_tuple(std::move(out), tokens.actions);
        })
        .def("take_combat_end", [](Run& run) -> py::object {
            auto end = run.take_combat_end();
            if (!end) return py::none();
            return py::make_tuple(end->reward, std::move(end->targets));
        })
        .def_property_readonly("act", [](const Run& run) { return run.state().act; })
        .def_property_readonly("floor", [](const Run& run) { return run.state().floorNum; })
        .def_property_readonly("hp", [](const Run& run) { return run.state().curHp; })
        .def_property_readonly("seed", [](const Run& run) { return run.state().seed; })
        .def_property_readonly("prefix", &Run::prefix)
        .def_property_readonly("combat", &Run::combat)
        .def_property_readonly("ended", &Run::ended)
        .def_property_readonly("won", &Run::won)
        .def_property_readonly("capped", &Run::capped)
        .def_property_readonly("act3_clear_floor", &Run::act3_clear_floor)
        .def_property_readonly("floor_ends", [](const Run& run) {
            py::list rows;
            for (const auto& [floor, hp] : run.floor_ends()) rows.append(py::make_tuple(floor, hp));
            return rows;
        })
        .def_property_readonly("choices", &Run::choices);
}
