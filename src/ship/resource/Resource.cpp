#include "ship/resource/Resource.h"
#include <spdlog/spdlog.h>
#include "ship/Context.h"

namespace Ship {
IResource::IResource(std::shared_ptr<ResourceInitData> initData) : mInitData(initData) {
}

IResource::~IResource() {
    // A static object can hold a resource until after the Context, and the logger with it, is gone.
    if (Context::GetRawInstance() != nullptr) {
        SPDLOG_TRACE("Resource Unloaded: {}\n", GetInitData()->Path);
    }
}

bool IResource::IsDirty() {
    return mIsDirty;
}

void IResource::Dirty() {
    mIsDirty = true;
}

std::shared_ptr<ResourceInitData> IResource::GetInitData() {
    return mInitData;
}
} // namespace Ship
