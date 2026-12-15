#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <vector>

namespace {

template <class Engine> class Devices {
    struct Device {
        std::unique_ptr<Engine> engine;
        int limit = 0, busy = 0;
        double cost = 0;
    };

    std::vector<Device> devices;
    mutable std::mutex lock;
    std::condition_variable room;

public:
    void add(std::unique_ptr<Engine> engine) { devices.push_back({ std::move(engine) }); }

    int count() const { return (int)devices.size(); }

    int capacity() const
    {
        const std::lock_guard<std::mutex> hold(lock);
        int slots = 0;
        for (const auto& device : devices)
            slots += device.limit;
        return slots;
    }

    template <class Prepare> int prepare(Prepare init)
    {
        for (auto& device : devices) {
            device.cost = 0;
            device.limit = init(*device.engine);
        }
        devices.erase(std::remove_if(devices.begin(), devices.end(), [](const Device& d) { return !d.limit; }), devices.end());
        return devices.empty();
    }

    template <class Run> int process(Run run)
    {
        if (devices.size() == 1)
            return run(*devices.front().engine);

        using Clock = std::chrono::steady_clock;
        std::unique_lock<std::mutex> hold(lock);
        for (;;) {
            Device* next = nullptr;
            bool working = false;
            for (auto& d : devices) {
                if (d.busy >= d.limit) {
                    working |= d.limit > 0;
                    continue;
                }
                if (!next || ((!d.cost || !next->cost) ? d.busy < next->busy : d.cost * (1 + d.busy) < next->cost * (1 + next->busy)))
                    next = &d;
            }
            if (!next) {
                if (!working)
                    return 1;
                room.wait(hold);
                continue;
            }

            next->busy++;
            hold.unlock();
            auto start = Clock::now();
            const int error = run(*next->engine);
            const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
            hold.lock();
            next->busy--;
            if (!error) {
                next->cost = next->cost ? next->cost + (elapsed - next->cost) * 0.125 : elapsed;
                room.notify_one();
                return 0;
            }
            next->limit = 0;
            room.notify_all();
        }
    }
};

}
