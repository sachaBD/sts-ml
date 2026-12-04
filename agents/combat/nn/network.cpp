#include "agents/combat/nn/network.hpp"
#include <stdexcept>
#include <string>
#include <toml++/toml.hpp>

namespace stsrl::nn {
namespace {
template <class T> T required(toml::node_view<const toml::node> node, const std::string& what) {
    if (const auto value = node.value<T>()) return *value;
    throw std::invalid_argument{"network.toml: missing or mistyped " + what};
}

const toml::array& array(toml::node_view<const toml::node> node, const std::string& what) {
    if (const auto* value = node.as_array()) return *value;
    throw std::invalid_argument{"network.toml: missing or mistyped " + what};
}
toml::table read_manifest(const std::filesystem::path& models) {
    const auto path = models / "network.toml";
    if (!std::filesystem::exists(path)) throw std::invalid_argument{"no network.toml in " + models.string()};
    return toml::parse_file(path.string());
}

std::vector<std::unique_ptr<infra::Backend>> load_backends(const std::filesystem::path& models,
                                                         const toml::table& manifest,
                                                         int width, Backends backends, std::size_t cuda_memory) {
    if ((backends == Backends::cuda) != (cuda_memory > 0))
        throw std::invalid_argument{"CUDA arena memory is required with, and only with, CUDA backends"};
    std::vector<std::unique_ptr<infra::Backend>> network;
    const auto& deployments = array(manifest["deployments"], "deployments");
    if (deployments.empty() && backends == Backends::all) throw std::invalid_argument{"network.toml has no deployments"};
    for (const auto& deployment : deployments) {
        const toml::node_view<const toml::node> d{deployment};
        std::vector<std::filesystem::path> files;
        for (const auto& file : array(d["files"], "deployment files"))
            files.push_back(models / required<std::string>(toml::node_view<const toml::node>{file}, "deployment file"));
        const auto lanes = required<int>(d["lanes"], "deployment lanes");
        if (backends == Backends::all) network.push_back(infra::gpu_backend(files, lanes));
    }
    const auto cpu = manifest["cpu"];
    const auto file = models / required<std::string>(cpu["file"], "cpu file");
    const auto lanes = required<int>(cpu["lanes"], "cpu lanes");
    const auto batch = required<int>(cpu["batch"], "cpu batch");
    network.push_back(backends == Backends::cuda ? infra::cuda_backend(file, lanes, batch, cuda_memory)
                                                : infra::cpu_backend(file, lanes, batch));
    for (const auto& backend : network)
        if (backend->width() != width) throw std::invalid_argument{backend->name() + " model token width does not match the encoder"};
    return network;
}

}  // namespace

std::vector<std::unique_ptr<infra::Backend>> load_backends(const std::filesystem::path& models,
                                                         int width, Backends backends, std::size_t cuda_memory) {
    return load_backends(models, read_manifest(models), width, backends, cuda_memory);
}

Network load_network(const std::filesystem::path& models, Backends backends, std::size_t cuda_memory) {
    const auto manifest = read_manifest(models);
    const auto encoding = encoding_from_name(required<std::string>(manifest["encoding"], "encoding"));
    return {encoding, load_backends(models, manifest, width, backends, cuda_memory)};
}
}  // namespace stsrl::nn
