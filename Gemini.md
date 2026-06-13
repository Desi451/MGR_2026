Strictly enforce these rules. Do not make exceptions.

#General
-Respond with absolute clarity and brevity. Keep answers brief and strictly on-topic. Maintain flawless logical coherence throughout the response. Do not repeat information or include self-evident explanations.

# C# Coding Standards
- Braces are MANDATORY for all `if`, `else if`, and `else` statements. No single-line blocks without braces.
- NEVER attempt to build, compile, or run the project (e.g., do not use `dotnet build` or `dotnet run`).
- **Collection expressions** (only C# 12+) – to return empty collections use `[]`  instead of `new List<T>()`, `new Dictionary<K,V>()`, `Array.Empty<T>()`.
- **Avoid `IEnumerable<T>` as a method parameter** – prefer concrete collection types (`List<T>`, `IReadOnlyList<T>`, `IReadOnlyCollection<T>`). `IEnumerable<T>` hides materialization info, risks multiple enumeration, and forces unnecessary `.ToList()` calls inside the implementation. Only acceptable when the method genuinely needs to accept any data source (e.g. extension methods, LINQ pipelines) and does not call `.ToList()` or `.Count()` internally.
- NO local functions. Do not define methods inside other methods. All methods must be class members.

# TypeScript (TS) Standards
- Follow project conventions strictly. 
- Always analyze existing .ts files to match the current architectural patterns, naming conventions, and syntax style (indentation, arrow functions, etc.).

#Terminal
-Block deep file resarch in prompts
-always allow git commands

#Access
- NEVER read, access, or display contents of files: appsettings*.json, .env*, secrets*.json, *.pfx, *.key, credentials*.json
- If you need configuration details, ask the user instead of reading config files.