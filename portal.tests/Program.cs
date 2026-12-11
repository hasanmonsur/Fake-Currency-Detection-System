using System.Text.Json.Nodes;
using BankNoteAI.Portal;
using BankNoteAI.Portal.Components.Administration;
using BankNoteAI.Portal.Components.Tables;
using Microsoft.AspNetCore.Components;
using Microsoft.AspNetCore.Components.Web;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.FileProviders;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.JSInterop;

var checks = 0;
void Check(bool condition, string name) {
    if (!condition) throw new InvalidOperationException("FAILED: " + name);
    checks++; Console.WriteLine("PASS: " + name);
}
var config = new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?> {
    ["TestingLogin:Enabled"] = "true", ["TestingLogin:Accounts:OPERATOR:Label"] = "Operator",
    ["TestingLogin:Accounts:OPERATOR:Username"] = "test.operator",
    ["TestingLogin:Accounts:OPERATOR:Password"] = "fixture-password-only",
}).Build();
Check(new TestingAccess(config, new TestEnvironment(Environments.Production)).Accounts.Count == 0,
    "Production ignores enabled testing credentials");
var disabled = new ConfigurationBuilder().AddConfiguration(config).AddInMemoryCollection(
    new Dictionary<string, string?> { ["TestingLogin:Enabled"] = "false" }).Build();
Check(new TestingAccess(disabled, new TestEnvironment(Environments.Development)).Accounts.Count == 0,
    "Development flag disables quick login");

var collection = new ServiceCollection().AddLogging();
collection.AddSingleton<IConfiguration>(config);
collection.AddSingleton<IWebHostEnvironment>(new TestEnvironment(Environments.Development));
collection.AddSingleton<TestingAccess>();
collection.AddSingleton<ApiSession>();
collection.AddSingleton<IJSRuntime>(new FakeJSRuntime());
using var services = collection.BuildServiceProvider();
await using var renderer = new HtmlRenderer(services, services.GetRequiredService<ILoggerFactory>());
async Task<string> Render<T>(Dictionary<string, object?>? parameters = null) where T : IComponent {
    return await renderer.Dispatcher.InvokeAsync(async () => {
        var result = await renderer.RenderComponentAsync<T>(ParameterView.FromDictionary(parameters ?? []));
        return result.ToHtmlString();
    });
}
var quickLogin = await Render<TestingLogins>();
Check(quickLogin.Contains("<table") && quickLogin.Contains("test.operator") && quickLogin.Contains("type=\"password\""),
    "Development quick login renders a credential table with masked passwords");
foreach (var kind in new[] { "Profiles", "Devices", "Models", "Audit" }) {
    var row = JsonNode.Parse("""{"id":"fixture","name":"Fixture","code":"BDT","denomination":1000,"series":"test","payload":{"action":"fixture"}}""")!;
    var html = await Render<RecordTable>(new() { ["Title"] = kind, ["Kind"] = kind, ["Items"] = new[] { row } });
    Check(html.Contains("<table") && html.Contains("<th") && !html.Contains("<pre"), kind + " renders tabular records");
}
var decision = JsonNode.Parse("""{"result":"UNSUPPORTED","id":"fixture","profile_key":"BDT:TEST","reasons":[{"code":"UNSUPPORTED_CURRENCY"}],"evidence":[],"quality":{"ok":false,"metrics":{"width":300}}}""")!;
var detail = await Render<DecisionDetails>(new() { ["Record"] = decision });
Check(detail.Contains("Decision reasons") && detail.Contains("Capture quality") && detail.Contains("<table") && !detail.Contains("<pre"),
    "Decision detail, reasons and quality use tables");

// Optional live rendering uses the private development configuration, never source passwords.
if (args.Length == 2 && args[0] == "--live-config") {
    var local = JsonNode.Parse(await File.ReadAllTextAsync(args[1]))!;
    var admin = local["TestingLogin"]!["Accounts"]!["ADMIN"]!;
    await services.GetRequiredService<ApiSession>().Login(admin["Username"]!.ToString(), admin["Password"]!.ToString());
    var html = await Render<UsersAccess>();
    Check(html.Contains("User directory") && html.Contains("<table") && html.Contains("test.admin") && !html.Contains("password_hash"),
        "Live administrator user directory renders from PostgreSQL-backed API");
}
Console.WriteLine($"{checks} portal checks passed.");

sealed class TestEnvironment(string name) : IWebHostEnvironment {
    public string EnvironmentName { get; set; } = name;
    public string ApplicationName { get; set; } = "BankNoteAI.Portal.Tests";
    public string ContentRootPath { get; set; } = Directory.GetCurrentDirectory();
    public IFileProvider ContentRootFileProvider { get; set; } = new NullFileProvider();
    public string WebRootPath { get; set; } = Directory.GetCurrentDirectory();
    public IFileProvider WebRootFileProvider { get; set; } = new NullFileProvider();
}

sealed class FakeJSRuntime : IJSRuntime {
    public ValueTask<TValue> InvokeAsync<TValue>(string identifier, object?[]? args) =>
        ValueTask.FromResult(default(TValue)!);
    public ValueTask<TValue> InvokeAsync<TValue>(string identifier, CancellationToken cancellationToken, object?[]? args) =>
        ValueTask.FromResult(default(TValue)!);
}
