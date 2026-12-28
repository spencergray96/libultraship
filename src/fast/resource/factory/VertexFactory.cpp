#include "fast/resource/factory/VertexFactory.h"
#include "fast/resource/type/Vertex.h"
#include "fast/StaticMeshCache.h"
#include "spdlog/spdlog.h"
#include "libultraship/libultra/gbi.h"
#include <tinyxml2.h>

namespace Fast {
std::shared_ptr<Ship::IResource>
ResourceFactoryBinaryVertexV0::ReadResource(std::shared_ptr<Ship::File> file,
                                            std::shared_ptr<Ship::ResourceInitData> initData) {
    if (!FileHasValidFormatAndReader(file, initData)) {
        return nullptr;
    }

    auto vertex = std::make_shared<Vertex>(initData);
    auto reader = std::get<std::shared_ptr<Ship::BinaryReader>>(file->Reader);

    uint32_t count = reader->ReadUInt32();
    vertex->VertexList.reserve(count);

    for (uint32_t i = 0; i < count; i++) {
        Vtx data;
        data.v.ob[0] = reader->ReadInt16();
        data.v.ob[1] = reader->ReadInt16();
        data.v.ob[2] = reader->ReadInt16();
        data.v.flag = reader->ReadUInt16();
        data.v.tc[0] = reader->ReadInt16();
        data.v.tc[1] = reader->ReadInt16();
        data.v.cn[0] = reader->ReadUByte();
        data.v.cn[1] = reader->ReadUByte();
        data.v.cn[2] = reader->ReadUByte();
        data.v.cn[3] = reader->ReadUByte();
        vertex->VertexList.push_back(data);
    }

    return vertex;
}

std::shared_ptr<Ship::IResource>
ResourceFactoryXMLVertexV0::ReadResource(std::shared_ptr<Ship::File> file,
                                         std::shared_ptr<Ship::ResourceInitData> initData) {
    if (!FileHasValidFormatAndReader(file, initData)) {
        return nullptr;
    }

    auto vertex = std::make_shared<Vertex>(initData);

    auto child =
        std::get<std::shared_ptr<tinyxml2::XMLDocument>>(file->Reader)->FirstChildElement()->FirstChildElement();

    while (child != nullptr) {
        std::string childName = child->Name();

        if (childName == "Vtx") {
            Vtx data;
            data.v.ob[0] = child->IntAttribute("X");
            data.v.ob[1] = child->IntAttribute("Y");
            data.v.ob[2] = child->IntAttribute("Z");
            // An archive vertex may carry wind (sturdy-bassoon#209 W1), a wobble (#216 W) or cloth (#359): its Flag
            // attribute, kept only in one of the three forms (fast/StaticMeshCache.h,
            // STATIC_BAKE_WIND_FLAG_*, _WOBBLE_FLAG_* and _CLOTH_FLAG_*). The wobble form takes bits 8-13
            // too, the depth (#222). Any other value loads as 0, as every flag did before: an archive
            // from another tool bends or fades only if it writes a form itself.
            const unsigned int flag = child->UnsignedAttribute("Flag", 0);
            data.v.flag = flag <= 0xFFFF && (StaticBakeWindCode((uint16_t)flag) != 0 ||
                                             StaticBakeWobbleCode((uint16_t)flag) != 0 ||
                                             StaticBakeClothCode((uint16_t)flag) != 0)
                              ? (uint16_t)flag
                              : 0;
            data.v.tc[0] = child->IntAttribute("S");
            data.v.tc[1] = child->IntAttribute("T");
            data.v.cn[0] = child->IntAttribute("R");
            data.v.cn[1] = child->IntAttribute("G");
            data.v.cn[2] = child->IntAttribute("B");
            data.v.cn[3] = child->IntAttribute("A");

            vertex->VertexList.push_back(data);
        }

        child = child->NextSiblingElement();
    }

    return vertex;
}
} // namespace Fast
