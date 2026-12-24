#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

// One synchronous team per producer. The caller participates as lane
// zero. Only native code runs on helpers, and no work outlives run().
class QueryWorkers {
  using Task = std::function<void(size_t, size_t)>;
  std::vector<std::thread> helpers;
  std::mutex mutex;
  std::condition_variable ready, finished;
  Task task;
  size_t generation = 0, pending = 0;
  bool stopping = false;
  std::exception_ptr error;

  void execute(size_t lane) {
    try {
      task(lane, helpers.size() + 1);
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex);
      if (!error)
        error = std::current_exception();
    }
  }

  void worker(size_t lane) {
    std::unique_lock<std::mutex> lock(mutex);
    size_t seen = 0;
    for (;;) {
      ready.wait(lock, [&] { return stopping || generation != seen; });
      if (stopping)
        return;
      seen = generation;
      lock.unlock();
      execute(lane);
      lock.lock();
      if (--pending == 0)
        finished.notify_one();
    }
  }

public:
  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (stopping)
        return;
      if (task)
        throw std::runtime_error("Cannot close a running query team");
      stopping = true;
    }
    ready.notify_all();
    for (auto &thread : helpers)
      thread.join();
  }

  explicit QueryWorkers(int count) {
    if (count < 1 || count > 8)
      throw std::invalid_argument("Expected 1 to 8 query threads");
    try {
      for (int i = 1; i < count; ++i)
        helpers.emplace_back(&QueryWorkers::worker, this, i);
    } catch (const std::system_error &) {
      // A process thread limit may leave fewer lanes than requested. The
      // caller always participates, so the existing team can still progress.
    } catch (...) {
      close();
      throw;
    }
  }
  ~QueryWorkers() { close(); }
  bool closed() {
    std::lock_guard<std::mutex> lock(mutex);
    return stopping;
  }
  size_t size() const { return helpers.size() + 1; }

  void run(Task work) {
    std::unique_lock<std::mutex> lock(mutex);
    if (stopping || task)
      throw std::runtime_error("Query team is closed or already in use");
    task = std::move(work);
    error = nullptr;
    pending = helpers.size();
    ++generation;
    lock.unlock();
    ready.notify_all();
    execute(0);
    lock.lock();
    finished.wait(lock, [&] { return pending == 0; });
    task = nullptr;
    if (error)
      std::rethrow_exception(error);
  }
};
