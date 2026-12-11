namespace BankNoteAI.Portal;

public sealed record TestingAccount(string Key, string Label, string Username, string Password);

public sealed class TestingAccess(IConfiguration config, IWebHostEnvironment environment)
{
    public IReadOnlyList<TestingAccount> Accounts =>
        !environment.IsDevelopment() || !config.GetValue<bool>("TestingLogin:Enabled") ? [] :
        config.GetSection("TestingLogin:Accounts").GetChildren()
            .Select(a => new TestingAccount(a.Key, a["Label"] ?? a.Key, a["Username"] ?? "", a["Password"] ?? ""))
            .Where(a => a.Username.Length > 0 && a.Password.Length >= 12).ToArray();
}
