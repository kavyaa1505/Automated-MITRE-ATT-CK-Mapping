"""
MITRE ATT&CK Classifier - Attack Mapper Module
==============================================
Maps NSL-KDD attack types to MITRE ATT&CK tactics for cybersecurity intelligence.
This module provides the critical mapping layer between network intrusion detection
and the MITRE ATT&CK framework.

Author: Cybersecurity Intelligence Layer
"""

import pandas as pd
from typing import Dict, Optional
from pathlib import Path

# Configuration
CONFIG = {
    # MITRE ATT&CK Tactics Mapping Dictionary
    # Maps NSL-KDD attack types to MITRE ATT&CK framework tactics
    "attack_to_tactic": {
        # Normal traffic - Benign activity
        "normal": "Benign",
        
        # Denial of Service (DoS) attacks -> Impact (TA0040)
        # These attacks aim to disrupt system availability and cause operational impact
        "neptune": "Impact",        # SYN-flood DoS attack
        "smurf": "Impact",          # ICMP broadcast DoS
        "pod": "Impact",            # Ping of Death DoS
        "teardrop": "Impact",       # Fragmented packet DoS
        "land": "Impact",           # Land attack (spoofed source/dest IP)
        "back": "Impact",           # Backdoor DoS
        "apache2": "Impact",        # Apache web server DoS
        "udpstorm": "Impact",       # UDP flood attack
        "processtable": "Impact",   # Process table overflow DoS
        "mailbomb": "Impact",       # Email bombing DoS
        
        # Probing/Reconnaissance attacks -> Discovery (TA0007)
        # These attacks gather information about the target network/system
        "ipsweep": "Discovery",     # IP sweep reconnaissance
        "nmap": "Discovery",        # Nmap port scanning
        "portsweep": "Discovery",   # Port sweep scanning
        "satan": "Discovery",       # SATAN vulnerability scanner
        "mscan": "Discovery",       # Mscan network scanner
        "saint": "Discovery",       # SAINT vulnerability scanner
        
        # Remote-to-Local (R2L) attacks -> Initial Access (TA0001)
        # These attacks gain initial access to the target system from remote
        "guess_passwd": "Initial Access",     # Password guessing
        "ftp_write": "Initial Access",        # FTP write access exploit
        "imap": "Initial Access",             # IMAP protocol exploit
        "phf": "Initial Access",              # PHF CGI script exploit
        "multihop": "Initial Access",         # Multi-hop attack
        "warezmaster": "Initial Access",      # Warezmaster FTP exploit
        "warezclient": "Initial Access",      # Warezclient FTP exploit
        "spy": "Initial Access",              # Spy malware
        "sendmail": "Initial Access",         # Sendmail exploit
        "named": "Initial Access",            # Named DNS exploit
        "snmpgetattack": "Initial Access",    # SNMP GET attack
        "snmpguess": "Initial Access",        # SNMP guessing attack
        "xlock": "Initial Access",            # Xlock screen lock exploit
        "xsnoop": "Initial Access",           # Xsnoop X server attack
        "worm": "Initial Access",             # Worm propagation
        
        # User-to-Root (U2R) attacks -> Privilege Escalation (TA0004)
        # These attacks escalate privileges from user to root/admin
        "buffer_overflow": "Privilege Escalation",    # Buffer overflow exploit
        "loadmodule": "Privilege Escalation",         # Loadable kernel module exploit
        "perl": "Privilege Escalation",               # Perl script exploit
        "rootkit": "Privilege Escalation",            # Rootkit installation
        "httptunnel": "Privilege Escalation",         # HTTP tunneling exploit
        "ps": "Privilege Escalation",                 # PS command exploit
        "sqlattack": "Privilege Escalation",          # SQL injection attack
        "xterm": "Privilege Escalation",             # Xterm exploit
    },
    
    # Default tactic for unmapped attack types
    "default_tactic": "Other",
    
    # MITRE ATT&CK Tactics with their IDs for reference
    "mitre_tactics": {
        "Benign": "N/A",
        "Discovery": "TA0007",
        "Initial Access": "TA0001", 
        "Privilege Escalation": "TA0004",
        "Impact": "TA0040",
        "Other": "N/A"
    }
}

class AttackMapper:
    """
    Maps NSL-KDD attack types to MITRE ATT&CK tactics.
    Provides the intelligence layer between raw intrusion detection and MITRE framework.
    """
    
    def __init__(self):
        """Initialize the AttackMapper with the mapping configuration."""
        self.attack_to_tactic = CONFIG["attack_to_tactic"]
        self.default_tactic = CONFIG["default_tactic"]
        self.mitre_tactics = CONFIG["mitre_tactics"]
        
        print("AttackMapper initialized")
        print(f"Mapping {len(self.attack_to_tactic)} attack types to MITRE tactics")
    
    def map_attack_to_tactic(self, attack_type: str) -> str:
        """
        Map a single attack type to its corresponding MITRE ATT&CK tactic.
        
        Args:
            attack_type: NSL-KDD attack type string
            
        Returns:
            str: Corresponding MITRE ATT&CK tactic
        """
        # Use case-insensitive matching for robustness
        attack_type_lower = attack_type.lower().strip()
        
        # Direct mapping lookup
        if attack_type_lower in self.attack_to_tactic:
            return self.attack_to_tactic[attack_type_lower]
        
        # Fallback to default tactic if not found
        return self.default_tactic
    
    def apply_mapping(self, df: pd.DataFrame, attack_column: str = "attack_type") -> pd.DataFrame:
        """
        Apply MITRE ATT&CK tactic mapping to a DataFrame.
        
        Args:
            df: DataFrame containing attack types
            attack_column: Name of the column containing attack types
            
        Returns:
            pd.DataFrame: DataFrame with added 'mitre_tactic' column
        """
        if attack_column not in df.columns:
            raise ValueError(f"Column '{attack_column}' not found in DataFrame")
        
        print(f"Applying MITRE ATT&CK mapping to {len(df)} records...")
        
        # Create new column with mapped tactics
        df['mitre_tactic'] = df[attack_column].apply(self.map_attack_to_tactic)
        
        # Print mapping statistics
        print(f"\nMITRE ATT&CK Tactic Distribution:")
        tactic_counts = df['mitre_tactic'].value_counts()
        for tactic, count in tactic_counts.items():
            percentage = (count / len(df)) * 100
            tactic_id = self.mitre_tactics.get(tactic, "N/A")
            print(f"  {tactic:20s} ({tactic_id}): {count:6d} ({percentage:5.1f}%)")
        
        # Check for unmapped attacks
        unmapped_attacks = df[df['mitre_tactic'] == self.default_tactic]['attack_type'].unique()
        if len(unmapped_attacks) > 0:
            print(f"\nWarning: {len(unmapped_attacks)} attack types mapped to '{self.default_tactic}':")
            for attack in unmapped_attacks:
                count = df[df['attack_type'] == attack].shape[0]
                print(f"  {attack}: {count} records")
        else:
            print(f"\nAll attack types successfully mapped to MITRE tactics!")
        
        return df
    
    def get_mapping_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Get comprehensive statistics about the attack-to-tactic mapping.
        
        Args:
            df: DataFrame with mapped tactics
            
        Returns:
            Dict: Mapping statistics
        """
        stats = {
            'total_records': len(df),
            'unique_attack_types': df['attack_type'].nunique(),
            'unique_tactics': df['mitre_tactic'].nunique(),
            'tactic_distribution': df['mitre_tactic'].value_counts().to_dict(),
            'attack_type_distribution': df['attack_type'].value_counts().to_dict(),
            'mapping_coverage': len(df[df['mitre_tactic'] != self.default_tactic]) / len(df)
        }
        
        return stats
    
    def create_attack_tactic_lookup_table(self) -> pd.DataFrame:
        """
        Create a lookup table showing all attack-to-tactic mappings.
        
        Returns:
            pd.DataFrame: Lookup table with attack types and their MITRE tactics
        """
        lookup_data = []
        for attack_type, tactic in self.attack_to_tactic.items():
            tactic_id = self.mitre_tactics.get(tactic, "N/A")
            lookup_data.append({
                'attack_type': attack_type,
                'mitre_tactic': tactic,
                'tactic_id': tactic_id
            })
        
        # Add default mapping info
        lookup_data.append({
            'attack_type': 'All other/unmapped attacks',
            'mitre_tactic': self.default_tactic,
            'tactic_id': self.mitre_tactics.get(self.default_tactic, "N/A")
        })
        
        lookup_df = pd.DataFrame(lookup_data)
        return lookup_df.sort_values('attack_type')
    
    def save_mapping_report(self, df: pd.DataFrame, output_path: Path) -> None:
        """
        Save a comprehensive mapping report to file.
        
        Args:
            df: DataFrame with mapped tactics
            output_path: Path to save the report
        """
        print(f"Saving mapping report to {output_path}...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("MITRE ATT&CK Attack Mapping Report\n")
            f.write("=" * 50 + "\n\n")
            
            # Basic statistics
            stats = self.get_mapping_statistics(df)
            f.write(f"Dataset Statistics:\n")
            f.write(f"  Total Records: {stats['total_records']:,}\n")
            f.write(f"  Unique Attack Types: {stats['unique_attack_types']}\n")
            f.write(f"  Unique MITRE Tactics: {stats['unique_tactics']}\n")
            f.write(f"  Mapping Coverage: {stats['mapping_coverage']:.1%}\n\n")
            
            # Tactic distribution
            f.write("MITRE ATT&CK Tactic Distribution:\n")
            f.write("-" * 30 + "\n")
            for tactic, count in stats['tactic_distribution'].items():
                percentage = (count / stats['total_records']) * 100
                tactic_id = self.mitre_tactics.get(tactic, "N/A")
                f.write(f"{tactic:20s} ({tactic_id}): {count:6,} ({percentage:5.1f}%)\n")
            
            f.write("\nAttack Type to MITRE Tactic Mapping:\n")
            f.write("-" * 40 + "\n")
            lookup_df = self.create_attack_tactic_lookup_table()
            for _, row in lookup_df.iterrows():
                f.write(f"{row['attack_type']:25s} -> {row['mitre_tactic']:20s} ({row['tactic_id']})\n")
        
        print(f"Mapping report saved successfully!")

def main():
    """
    Main function to demonstrate attack mapping functionality.
    """
    print("MITRE ATT&CK Classifier - Attack Mapper")
    print("=" * 50)
    
    # Create sample data for demonstration
    sample_attacks = [
        "normal", "neptune", "nmap", "guess_passwd", "buffer_overflow",
        "smurf", "portsweep", "warezclient", "rootkit", "unknown_attack"
    ]
    
    sample_df = pd.DataFrame({
        'attack_type': sample_attacks * 10  # Repeat for sample size
    })
    
    # Initialize mapper
    mapper = AttackMapper()
    
    # Apply mapping
    mapped_df = mapper.apply_mapping(sample_df)
    
    # Display results
    print(f"\nSample Mapping Results:")
    print(mapped_df[['attack_type', 'mitre_tactic']].head(10))
    
    # Create and display lookup table
    lookup_df = mapper.create_attack_tactic_lookup_table()
    print(f"\nComplete Attack-to-Tactic Lookup Table:")
    print(lookup_df.to_string(index=False))
    
    return mapper, mapped_df

if __name__ == "__main__":
    main()
