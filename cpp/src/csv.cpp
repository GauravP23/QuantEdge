#include "quantedge/csv.hpp"

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace quantedge {
namespace {

std::vector<std::string> split(const std::string& line, char delimiter) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (start <= line.size()) {
        const std::size_t end = line.find(delimiter, start);
        if (end == std::string::npos) {
            fields.push_back(line.substr(start));
            break;
        }
        fields.push_back(line.substr(start, end - start));
        start = end + 1;
    }
    return fields;
}

double as_double(const std::vector<std::string>& fields, int index, std::size_t line_no) {
    try {
        return std::stod(fields.at(static_cast<std::size_t>(index)));
    } catch (const std::exception&) {
        throw std::runtime_error("invalid number on CSV line " + std::to_string(line_no));
    }
}

}  // namespace

std::vector<Event> load_events(const std::string& path, std::size_t limit) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open data file: " + path);
    std::string header_line;
    if (!std::getline(input, header_line)) throw std::runtime_error("empty data file");
    if (!header_line.empty() && header_line.back() == '\r') header_line.pop_back();
    const auto header = split(header_line, ',');
    std::unordered_map<std::string, int> column;
    for (std::size_t i = 0; i < header.size(); ++i) column[header[i]] = static_cast<int>(i);

    const char* required[] = {"timestamp_ns", "bid_price", "ask_price", "bid_size",
                              "ask_size", "last_price", "volume"};
    for (const char* name : required) {
        if (column.find(name) == column.end()) {
            throw std::runtime_error(std::string("missing CSV column: ") + name);
        }
    }
    const auto label_it = column.find("label");

    std::vector<Event> events;
    std::string line;
    std::size_t line_no = 1;
    while (std::getline(input, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto fields = split(line, ',');
        Event event;
        try {
            event.timestamp_ns = std::stoll(fields.at(static_cast<std::size_t>(column["timestamp_ns"])));
            event.bid_price = as_double(fields, column["bid_price"], line_no);
            event.ask_price = as_double(fields, column["ask_price"], line_no);
            event.bid_size = as_double(fields, column["bid_size"], line_no);
            event.ask_size = as_double(fields, column["ask_size"], line_no);
            event.last_price = as_double(fields, column["last_price"], line_no);
            event.volume = as_double(fields, column["volume"], line_no);
            event.label = label_it != column.end()
                              ? static_cast<int>(std::stol(fields.at(static_cast<std::size_t>(label_it->second))))
                              : -1;
        } catch (const std::exception&) {
            throw std::runtime_error("invalid CSV row at line " + std::to_string(line_no));
        }
        events.push_back(event);
        if (limit > 0 && events.size() >= limit) break;
    }
    if (events.empty()) throw std::runtime_error("no events loaded");
    return events;
}

std::string json_escape(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (const char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c;
        }
    }
    return out;
}

}  // namespace quantedge
